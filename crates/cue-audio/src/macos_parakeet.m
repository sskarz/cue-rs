#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const int32_t kParakeetChunkSamples = 240000; // 15.0s at 16 kHz
// Overlap between consecutive 15 s windows. The model always consumes a 15 s window, so
// long utterances advance by (15 s - 1 s) and the overlapping 1 s of audio lets us stitch
// transcripts without splitting words at the window boundary.
static const int32_t kParakeetChunkOverlapSamples = 16000; // 1.0s at 16 kHz
static const int32_t kParakeetMelBins = 128;
static const int32_t kParakeetMelFrames = 1501;
static const int32_t kParakeetEncDim = 1024;
static const int32_t kParakeetMaxEncFrames = 188;
static const int32_t kParakeetDecLayers = 2;
static const int32_t kParakeetDecHidden = 640;
static const int32_t kParakeetMaxSymbolsPerFrame = 10;

@interface CueParakeetEngineCache : NSObject
@property (nonatomic, copy) NSString *modelDir;
@property (nonatomic, strong) MLModel *preprocessor;
@property (nonatomic, strong) MLModel *encoder;
@property (nonatomic, strong) MLModel *decoder;
@property (nonatomic, strong) MLModel *jointDecision;
@property (nonatomic, strong) NSDictionary<NSNumber *, NSString *> *vocab;
@property (nonatomic, assign) int32_t blankId;
@end

@implementation CueParakeetEngineCache
@end

static NSLock *cue_parakeet_lock(void) {
    static NSLock *lock = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        lock = [[NSLock alloc] init];
    });
    return lock;
}

static CueParakeetEngineCache *gParakeetCache = nil;

static void cue_set_err(char **out_err, NSString *msg) {
    if (out_err == NULL) {
        return;
    }
    const char *utf8 = msg != nil ? msg.UTF8String : "Parakeet CoreML error";
    *out_err = strdup(utf8 != NULL ? utf8 : "Parakeet CoreML error");
}

static BOOL cue_bundle_files_exist(NSString *dir) {
    if (dir.length == 0) {
        return NO;
    }
    NSFileManager *fm = [NSFileManager defaultManager];
    NSArray<NSString *> *models = @[
        @"Preprocessor.mlmodelc",
        @"Encoder.mlmodelc",
        @"Decoder.mlmodelc",
        @"JointDecision.mlmodelc"
    ];
    for (NSString *m in models) {
        BOOL isDir = NO;
        NSString *p = [dir stringByAppendingPathComponent:m];
        if (![fm fileExistsAtPath:p isDirectory:&isDir] || !isDir) {
            return NO;
        }
    }
    NSString *vocabPath = [dir stringByAppendingPathComponent:@"parakeet_vocab.json"];
    if (![fm fileExistsAtPath:vocabPath]) {
        return NO;
    }
    return YES;
}

static MLModel *cue_load_mlmodel(
    NSString *dir,
    NSString *name,
    MLComputeUnits units,
    NSError **outError
) {
    NSURL *url = [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:name]];
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = units;
    return [MLModel modelWithContentsOfURL:url configuration:cfg error:outError];
}

static NSDictionary<NSNumber *, NSString *> *cue_load_vocab(
    NSString *dir,
    int32_t *outBlankId,
    NSError **outError
) {
    NSString *vocabPath = [dir stringByAppendingPathComponent:@"parakeet_vocab.json"];
    NSData *data = [NSData dataWithContentsOfFile:vocabPath options:0 error:outError];
    if (data == nil) {
        return nil;
    }
    id json = [NSJSONSerialization JSONObjectWithData:data options:0 error:outError];
    if (json == nil) {
        return nil;
    }
    NSMutableDictionary<NSNumber *, NSString *> *map = [NSMutableDictionary dictionary];
    int32_t maxId = 0;
    if ([json isKindOfClass:[NSDictionary class]]) {
        NSDictionary *dict = (NSDictionary *)json;
        for (id key in dict) {
            id val = dict[key];
            if (![val isKindOfClass:[NSString class]]) {
                continue;
            }
            NSInteger idx = [key integerValue];
            if (idx >= 0) {
                map[@((int32_t)idx)] = (NSString *)val;
                if ((int32_t)idx > maxId) {
                    maxId = (int32_t)idx;
                }
            }
        }
    } else if ([json isKindOfClass:[NSArray class]]) {
        NSArray *arr = (NSArray *)json;
        for (NSUInteger i = 0; i < arr.count; i++) {
            id val = arr[i];
            if ([val isKindOfClass:[NSString class]]) {
                map[@((int32_t)i)] = (NSString *)val;
                maxId = (int32_t)i;
            }
        }
    }
    if (outBlankId != NULL) {
        // Parakeet TDT v2 uses 1024-token SentencePiece vocab (blank=1024);
        // Parakeet TDT v3 / Ultra uses 8192-token vocab (blank=8192).
        *outBlankId = (maxId > 2048) ? 8192 : 1024;
    }
    return map;
}

static CueParakeetEngineCache *cue_ensure_loaded_locked(NSString *dir, char **out_err) {
    if (gParakeetCache != nil && [gParakeetCache.modelDir isEqualToString:dir]) {
        return gParakeetCache;
    }
    gParakeetCache = nil;

    if (!cue_bundle_files_exist(dir)) {
        cue_set_err(out_err, [NSString stringWithFormat:@"Incomplete Parakeet CoreML bundle at %@", dir]);
        return nil;
    }

    NSError *err = nil;
    int32_t blankId = 1024;
    NSDictionary<NSNumber *, NSString *> *vocab = cue_load_vocab(dir, &blankId, &err);
    if (vocab == nil) {
        cue_set_err(out_err, err.localizedDescription ?: @"Failed to load parakeet_vocab.json");
        return nil;
    }

    MLModel *preprocessor = cue_load_mlmodel(dir, @"Preprocessor.mlmodelc", MLComputeUnitsCPUOnly, &err);
    if (preprocessor == nil) {
        cue_set_err(out_err, [NSString stringWithFormat:@"Failed to load Preprocessor.mlmodelc: %@", err.localizedDescription]);
        return nil;
    }

    MLModel *encoder = cue_load_mlmodel(dir, @"Encoder.mlmodelc", MLComputeUnitsCPUAndNeuralEngine, &err);
    if (encoder == nil) {
        cue_set_err(out_err, [NSString stringWithFormat:@"Failed to load Encoder.mlmodelc: %@", err.localizedDescription]);
        return nil;
    }

    MLModel *decoder = cue_load_mlmodel(dir, @"Decoder.mlmodelc", MLComputeUnitsCPUOnly, &err);
    if (decoder == nil) {
        cue_set_err(out_err, [NSString stringWithFormat:@"Failed to load Decoder.mlmodelc: %@", err.localizedDescription]);
        return nil;
    }

    MLModel *joint = cue_load_mlmodel(dir, @"JointDecision.mlmodelc", MLComputeUnitsCPUOnly, &err);
    if (joint == nil) {
        cue_set_err(out_err, [NSString stringWithFormat:@"Failed to load JointDecision.mlmodelc: %@", err.localizedDescription]);
        return nil;
    }

    CueParakeetEngineCache *cache = [[CueParakeetEngineCache alloc] init];
    cache.modelDir = dir;
    cache.preprocessor = preprocessor;
    cache.encoder = encoder;
    cache.decoder = decoder;
    cache.jointDecision = joint;
    cache.vocab = vocab;
    cache.blankId = blankId;
    gParakeetCache = cache;
    return cache;
}

static inline float cue_read_f32(MLMultiArray *arr, NSInteger offset) {
    if (arr.dataType == MLMultiArrayDataTypeFloat32) {
        return ((const float *)arr.dataPointer)[offset];
    }
    return [arr[offset] floatValue];
}

static inline int32_t cue_read_i32(MLMultiArray *arr, NSInteger offset) {
    if (arr.dataType == MLMultiArrayDataTypeInt32) {
        return ((const int32_t *)arr.dataPointer)[offset];
    }
    return [arr[offset] intValue];
}

static void cue_copy_3d_f32(
    MLMultiArray *src,
    MLMultiArray *dst,
    int32_t d0,
    int32_t d1,
    int32_t d2
) {
    const float *srcPtr = (const float *)src.dataPointer;
    float *dstPtr = (float *)dst.dataPointer;
    NSInteger s0 = src.strides[0].integerValue;
    NSInteger s1 = src.strides[1].integerValue;
    NSInteger s2 = src.strides[2].integerValue;
    NSInteger t0 = dst.strides[0].integerValue;
    NSInteger t1 = dst.strides[1].integerValue;
    NSInteger t2 = dst.strides[2].integerValue;

    if (s2 == 1 && t2 == 1) {
        for (int32_t i = 0; i < d0; i++) {
            for (int32_t j = 0; j < d1; j++) {
                memcpy(dstPtr + i * t0 + j * t1, srcPtr + i * s0 + j * s1, (size_t)d2 * sizeof(float));
            }
        }
    } else {
        for (int32_t i = 0; i < d0; i++) {
            for (int32_t j = 0; j < d1; j++) {
                for (int32_t k = 0; k < d2; k++) {
                    dstPtr[i * t0 + j * t1 + k * t2] = srcPtr[i * s0 + j * s1 + k * s2];
                }
            }
        }
    }
}

static BOOL cue_run_chunk(
    CueParakeetEngineCache *cache,
    const float *samples,
    int32_t sampleCount,
    NSMutableArray<NSNumber *> *outTokens,
    char **out_err
) {
    NSError *err = nil;

    // 1. Preprocessor: audio_signal [1, 240000], audio_length [1]
    MLMultiArray *audioArr = [[MLMultiArray alloc]
        initWithShape:@[@1, @(kParakeetChunkSamples)]
             dataType:MLMultiArrayDataTypeFloat32
                error:&err];
    if (audioArr == nil) {
        cue_set_err(out_err, err.localizedDescription ?: @"Failed to allocate audio_signal");
        return NO;
    }
    float *audioPtr = (float *)audioArr.dataPointer;
    NSInteger audioStride = audioArr.strides[1].integerValue;
    if (audioStride == 1) {
        memcpy(audioPtr, samples, (size_t)sampleCount * sizeof(float));
        if (sampleCount < kParakeetChunkSamples) {
            memset(
                audioPtr + sampleCount,
                0,
                (size_t)(kParakeetChunkSamples - sampleCount) * sizeof(float)
            );
        }
    } else {
        for (int32_t i = 0; i < sampleCount; i++) {
            audioPtr[i * audioStride] = samples[i];
        }
        for (int32_t i = sampleCount; i < kParakeetChunkSamples; i++) {
            audioPtr[i * audioStride] = 0.0f;
        }
    }

    MLMultiArray *audioLenArr = [[MLMultiArray alloc]
        initWithShape:@[@1]
             dataType:MLMultiArrayDataTypeInt32
                error:&err];
    if (audioLenArr == nil) {
        cue_set_err(out_err, err.localizedDescription ?: @"Failed to allocate audio_length");
        return NO;
    }
    ((int32_t *)audioLenArr.dataPointer)[0] = sampleCount;

    MLDictionaryFeatureProvider *preIn = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{
            @"audio_signal": audioArr,
            @"audio_length": audioLenArr,
        }
                     error:&err];
    if (preIn == nil) {
        cue_set_err(out_err, err.localizedDescription ?: @"Failed to build Preprocessor input");
        return NO;
    }
    id<MLFeatureProvider> preOut = [cache.preprocessor predictionFromFeatures:preIn error:&err];
    if (preOut == nil) {
        cue_set_err(out_err, [NSString stringWithFormat:@"Preprocessor failed: %@", err.localizedDescription]);
        return NO;
    }

    MLMultiArray *melRaw = [preOut featureValueForName:@"mel"].multiArrayValue;
    MLMultiArray *melLenRaw = [preOut featureValueForName:@"mel_length"].multiArrayValue;
    if (melRaw == nil || melLenRaw == nil) {
        cue_set_err(out_err, @"Preprocessor output missing mel or mel_length");
        return NO;
    }

    int32_t melLen = cue_read_i32(melLenRaw, 0);
    if (melLen <= 0) {
        return YES;
    }
    if (melLen > kParakeetMelFrames) {
        melLen = kParakeetMelFrames;
    }

    MLMultiArray *melForEnc = melRaw;
    BOOL melShapeMatches = (melRaw.shape.count == 3 &&
                            melRaw.shape[0].integerValue == 1 &&
                            melRaw.shape[1].integerValue == kParakeetMelBins &&
                            melRaw.shape[2].integerValue == kParakeetMelFrames &&
                            melRaw.dataType == MLMultiArrayDataTypeFloat32);
    if (!melShapeMatches) {
        MLMultiArray *paddedMel = [[MLMultiArray alloc]
            initWithShape:@[@1, @(kParakeetMelBins), @(kParakeetMelFrames)]
                 dataType:MLMultiArrayDataTypeFloat32
                    error:&err];
        if (paddedMel == nil) {
            cue_set_err(out_err, err.localizedDescription ?: @"Failed to allocate mel buffer");
            return NO;
        }
        float *dstPtr = (float *)paddedMel.dataPointer;
        NSInteger dstTotal = paddedMel.strides[0].integerValue;
        memset(dstPtr, 0, (size_t)dstTotal * sizeof(float));

        int32_t srcBins = (int32_t)MIN(melRaw.shape[1].integerValue, kParakeetMelBins);
        int32_t srcFrames = (int32_t)MIN(melRaw.shape[2].integerValue, kParakeetMelFrames);
        NSInteger s1 = melRaw.strides[1].integerValue;
        NSInteger s2 = melRaw.strides[2].integerValue;
        NSInteger d1 = paddedMel.strides[1].integerValue;
        NSInteger d2 = paddedMel.strides[2].integerValue;
        for (int32_t b = 0; b < srcBins; b++) {
            for (int32_t f = 0; f < srcFrames; f++) {
                dstPtr[b * d1 + f * d2] = cue_read_f32(melRaw, b * s1 + f * s2);
            }
        }
        melForEnc = paddedMel;
    }

    MLMultiArray *melLenArr = [[MLMultiArray alloc]
        initWithShape:@[@1]
             dataType:MLMultiArrayDataTypeInt32
                error:&err];
    if (melLenArr == nil) {
        cue_set_err(out_err, err.localizedDescription ?: @"Failed to allocate mel_length");
        return NO;
    }
    ((int32_t *)melLenArr.dataPointer)[0] = melLen;

    // 2. Encoder: mel [1, 128, 1501], mel_length [1] -> encoder [1, 1024, 188], encoder_length [1]
    MLDictionaryFeatureProvider *encIn = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{
            @"mel": melForEnc,
            @"mel_length": melLenArr,
        }
                     error:&err];
    if (encIn == nil) {
        cue_set_err(out_err, err.localizedDescription ?: @"Failed to build Encoder input");
        return NO;
    }
    id<MLFeatureProvider> encOut = [cache.encoder predictionFromFeatures:encIn error:&err];
    if (encOut == nil) {
        cue_set_err(out_err, [NSString stringWithFormat:@"Encoder failed: %@", err.localizedDescription]);
        return NO;
    }

    MLMultiArray *encArr = [encOut featureValueForName:@"encoder"].multiArrayValue;
    MLMultiArray *encLenArr = [encOut featureValueForName:@"encoder_length"].multiArrayValue;
    if (encArr == nil || encLenArr == nil) {
        cue_set_err(out_err, @"Encoder output missing encoder or encoder_length");
        return NO;
    }

    int32_t encFramesTotal = (int32_t)encArr.shape[2].integerValue;
    int32_t encLen = cue_read_i32(encLenArr, 0);
    if (encLen <= 0) {
        return YES;
    }
    if (encLen > encFramesTotal) {
        encLen = encFramesTotal;
    }
    if (encLen > kParakeetMaxEncFrames) {
        encLen = kParakeetMaxEncFrames;
    }

    // 3. TDT Greedy Decoder + JointDecision loop
    MLMultiArray *targetsArr = [[MLMultiArray alloc]
        initWithShape:@[@1, @1]
             dataType:MLMultiArrayDataTypeInt32
                error:&err];
    MLMultiArray *targetLenArr = [[MLMultiArray alloc]
        initWithShape:@[@1]
             dataType:MLMultiArrayDataTypeInt32
                error:&err];
    MLMultiArray *hArr = [[MLMultiArray alloc]
        initWithShape:@[@(kParakeetDecLayers), @1, @(kParakeetDecHidden)]
             dataType:MLMultiArrayDataTypeFloat32
                error:&err];
    MLMultiArray *cArr = [[MLMultiArray alloc]
        initWithShape:@[@(kParakeetDecLayers), @1, @(kParakeetDecHidden)]
             dataType:MLMultiArrayDataTypeFloat32
                error:&err];
    MLMultiArray *encStepArr = [[MLMultiArray alloc]
        initWithShape:@[@1, @(kParakeetEncDim), @1]
             dataType:MLMultiArrayDataTypeFloat32
                error:&err];
    if (!targetsArr || !targetLenArr || !hArr || !cArr || !encStepArr) {
        cue_set_err(out_err, err.localizedDescription ?: @"Failed to allocate TDT decoder arrays");
        return NO;
    }

    memset(hArr.dataPointer, 0, (size_t)hArr.count * sizeof(float));
    memset(cArr.dataPointer, 0, (size_t)cArr.count * sizeof(float));
    ((int32_t *)targetLenArr.dataPointer)[0] = 1;
    ((int32_t *)targetsArr.dataPointer)[0] = cache.blankId;

    // Initial decoder step with blank/SOS token
    MLDictionaryFeatureProvider *initDecIn = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{
            @"targets": targetsArr,
            @"target_length": targetLenArr,
            @"h_in": hArr,
            @"c_in": cArr,
        }
                     error:&err];
    id<MLFeatureProvider> decOut = [cache.decoder predictionFromFeatures:initDecIn error:&err];
    if (decOut == nil) {
        cue_set_err(out_err, [NSString stringWithFormat:@"Initial Decoder step failed: %@", err.localizedDescription]);
        return NO;
    }
    MLMultiArray *decoderStep = [decOut featureValueForName:@"decoder"].multiArrayValue;
    MLMultiArray *hNext = [decOut featureValueForName:@"h_out"].multiArrayValue;
    MLMultiArray *cNext = [decOut featureValueForName:@"c_out"].multiArrayValue;
    if (!decoderStep || !hNext || !cNext) {
        cue_set_err(out_err, @"Decoder output missing decoder/h_out/c_out");
        return NO;
    }
    cue_copy_3d_f32(hNext, hArr, kParakeetDecLayers, 1, kParakeetDecHidden);
    cue_copy_3d_f32(cNext, cArr, kParakeetDecLayers, 1, kParakeetDecHidden);

    const float *encPtr = (const float *)encArr.dataPointer;
    NSInteger encS1 = encArr.strides[1].integerValue;
    NSInteger encS2 = encArr.strides[2].integerValue;
    float *encStepPtr = (float *)encStepArr.dataPointer;
    NSInteger stepS1 = encStepArr.strides[1].integerValue;
    BOOL encIsF32 = (encArr.dataType == MLMultiArrayDataTypeFloat32);

    int32_t t = 0;
    int32_t symbolsOnFrame = 0;
    while (t < encLen) {
        if (encIsF32) {
            for (int32_t d = 0; d < kParakeetEncDim; d++) {
                encStepPtr[d * stepS1] = encPtr[d * encS1 + t * encS2];
            }
        } else {
            for (int32_t d = 0; d < kParakeetEncDim; d++) {
                encStepPtr[d * stepS1] = cue_read_f32(encArr, d * encS1 + t * encS2);
            }
        }

        MLDictionaryFeatureProvider *jointIn = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{
                @"encoder_step": encStepArr,
                @"decoder_step": decoderStep,
            }
                         error:&err];
        id<MLFeatureProvider> jointOut = [cache.jointDecision predictionFromFeatures:jointIn error:&err];
        if (jointOut == nil) {
            cue_set_err(out_err, [NSString stringWithFormat:@"JointDecision failed: %@", err.localizedDescription]);
            return NO;
        }

        MLMultiArray *tokArr = [jointOut featureValueForName:@"token_id"].multiArrayValue;
        MLMultiArray *durArr = [jointOut featureValueForName:@"duration"].multiArrayValue;
        if (!tokArr || !durArr) {
            cue_set_err(out_err, @"JointDecision output missing token_id or duration");
            return NO;
        }

        int32_t tokenId = cue_read_i32(tokArr, 0);
        int32_t duration = cue_read_i32(durArr, 0);
        if (duration < 0) {
            duration = 0;
        } else if (duration > 4) {
            duration = 4;
        }

        if (tokenId == cache.blankId) {
            t += (duration > 0) ? duration : 1;
            symbolsOnFrame = 0;
        } else {
            [outTokens addObject:@(tokenId)];
            ((int32_t *)targetsArr.dataPointer)[0] = tokenId;

            MLDictionaryFeatureProvider *stepDecIn = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{
                    @"targets": targetsArr,
                    @"target_length": targetLenArr,
                    @"h_in": hArr,
                    @"c_in": cArr,
                }
                             error:&err];
            id<MLFeatureProvider> stepDecOut = [cache.decoder predictionFromFeatures:stepDecIn error:&err];
            if (stepDecOut == nil) {
                cue_set_err(out_err, [NSString stringWithFormat:@"Decoder step failed: %@", err.localizedDescription]);
                return NO;
            }
            decoderStep = [stepDecOut featureValueForName:@"decoder"].multiArrayValue;
            hNext = [stepDecOut featureValueForName:@"h_out"].multiArrayValue;
            cNext = [stepDecOut featureValueForName:@"c_out"].multiArrayValue;
            if (!decoderStep || !hNext || !cNext) {
                cue_set_err(out_err, @"Decoder step missing outputs");
                return NO;
            }
            cue_copy_3d_f32(hNext, hArr, kParakeetDecLayers, 1, kParakeetDecHidden);
            cue_copy_3d_f32(cNext, cArr, kParakeetDecLayers, 1, kParakeetDecHidden);

            if (duration > 0) {
                t += duration;
                symbolsOnFrame = 0;
            } else {
                symbolsOnFrame += 1;
                if (symbolsOnFrame >= kParakeetMaxSymbolsPerFrame) {
                    t += 1;
                    symbolsOnFrame = 0;
                }
            }
        }
    }

    return YES;
}

static NSString *cue_decode_tokens(
    NSArray<NSNumber *> *tokens,
    NSDictionary<NSNumber *, NSString *> *vocab,
    int32_t blankId
) {
    NSMutableString *raw = [NSMutableString string];
    for (NSNumber *num in tokens) {
        int32_t tid = num.intValue;
        if (tid < 0 || tid >= blankId) {
            continue;
        }
        NSString *piece = vocab[num];
        if (piece.length == 0) {
            continue;
        }
        if ([piece hasPrefix:@"<"] && [piece hasSuffix:@">"]) {
            continue;
        }
        [raw appendString:piece];
    }
    // Replace SentencePiece word-boundary marker U+2581 ("▁") with ASCII space.
    NSString *spaced = [raw stringByReplacingOccurrencesOfString:@"\u2581" withString:@" "];
    NSArray<NSString *> *parts = [spaced componentsSeparatedByCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    NSMutableArray<NSString *> *nonEmpty = [NSMutableArray array];
    for (NSString *p in parts) {
        if (p.length > 0) {
            [nonEmpty addObject:p];
        }
    }
    return [nonEmpty componentsJoinedByString:@" "];
}

// Lowercase a word and strip surrounding punctuation for overlap comparison.
static NSString *cue_normalize_overlap_word(NSString *word) {
    NSCharacterSet *nonAlnum = [[NSCharacterSet alphanumericCharacterSet] invertedSet];
    NSCharacterSet *apostrophe = [NSCharacterSet characterSetWithCharactersInString:@"'"];
    NSString *lower = word.lowercaseString;
    NSMutableString *kept = [NSMutableString stringWithCapacity:lower.length];
    for (NSUInteger i = 0; i < lower.length; i++) {
        unichar c = [lower characterAtIndex:i];
        if (![nonAlnum characterIsMember:c] || [apostrophe characterIsMember:c]) {
            [kept appendFormat:@"%C", c];
        }
    }
    // Trim apostrophes from both ends (e.g. "'hello'").
    return [kept stringByTrimmingCharactersInSet:apostrophe];
}

static BOOL cue_words_overlap(NSString *a, NSString *b) {
    NSString *na = cue_normalize_overlap_word(a);
    NSString *nb = cue_normalize_overlap_word(b);
    if (na.length == 0 || nb.length == 0) {
        return NO;
    }
    if ([na isEqualToString:nb]) {
        return YES;
    }
    // A window boundary can clip the final word of chunk N ("close") while chunk N+1
    // hears the full word ("closest"). Treat a >=3-character prefix relationship as the
    // same word so the more complete form wins instead of duplicating it.
    NSUInteger minLen = 3;
    if (na.length >= minLen && nb.length > na.length && [nb hasPrefix:na]) {
        return YES;
    }
    if (nb.length >= minLen && na.length > nb.length && [na hasPrefix:nb]) {
        return YES;
    }
    return NO;
}

// Stitch per-window transcripts that overlap by ~1 s of audio: drop the duplicated
// suffix/prefix words and prefer the more complete spelling of a boundary-split word.
static NSString *cue_merge_overlapping_transcripts(NSArray<NSString *> *chunkTexts) {
    if (chunkTexts.count == 0) {
        return @"";
    }
    NSMutableArray<NSString *> *merged = [NSMutableArray array];
    for (NSString *chunk in chunkTexts) {
        NSArray<NSString *> *next = [chunk componentsSeparatedByCharactersInSet:
            [NSCharacterSet whitespaceAndNewlineCharacterSet]];
        NSMutableArray<NSString *> *nextWords = [NSMutableArray arrayWithCapacity:next.count];
        for (NSString *w in next) {
            if (w.length > 0) {
                [nextWords addObject:w];
            }
        }
        if (nextWords.count == 0) {
            continue;
        }
        if (merged.count == 0) {
            [merged addObjectsFromArray:nextWords];
            continue;
        }
        NSUInteger maxK = MIN((NSUInteger)6, MIN(merged.count, nextWords.count));
        NSUInteger matched = 0;
        for (NSUInteger k = maxK; k >= 1; k--) {
            BOOL allOverlap = YES;
            for (NSUInteger i = 0; i < k; i++) {
                NSString *tail = merged[merged.count - k + i];
                NSString *head = nextWords[i];
                BOOL exact = [cue_normalize_overlap_word(tail) isEqualToString:cue_normalize_overlap_word(head)];
                BOOL lastFuzzy = (i == k - 1) && cue_words_overlap(tail, head);
                if (!exact && !lastFuzzy) {
                    allOverlap = NO;
                    break;
                }
            }
            if (allOverlap) {
                matched = k;
                break;
            }
        }
        if (matched > 0) {
            // Resolve a fuzzy final word in favour of the longer (less clipped) spelling.
            NSString *tail = merged[merged.count - 1];
            NSString *head = nextWords[matched - 1];
            if (cue_normalize_overlap_word(head).length > cue_normalize_overlap_word(tail).length) {
                merged[merged.count - 1] = head;
            }
            for (NSUInteger i = matched; i < nextWords.count; i++) {
                [merged addObject:nextWords[i]];
            }
        } else {
            // Even without a clean multi-word overlap, check the single boundary word.
            NSString *tail = merged.lastObject;
            NSString *head = nextWords.firstObject;
            if (cue_words_overlap(tail, head)) {
                if (cue_normalize_overlap_word(head).length > cue_normalize_overlap_word(tail).length) {
                    merged[merged.count - 1] = head;
                }
                for (NSUInteger i = 1; i < nextWords.count; i++) {
                    [merged addObject:nextWords[i]];
                }
            } else {
                [merged addObjectsFromArray:nextWords];
            }
        }
    }
    return [merged componentsJoinedByString:@" "];
}

int cue_macos_parakeet_is_bundle_valid(const char *model_dir) {
    if (model_dir == NULL || model_dir[0] == '\0') {
        return 0;
    }
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:model_dir];
        return cue_bundle_files_exist(dir) ? 1 : 0;
    }
}

int cue_macos_parakeet_warm_load(const char *model_dir, char **out_err) {
    if (out_err != NULL) {
        *out_err = NULL;
    }
    if (model_dir == NULL || model_dir[0] == '\0') {
        cue_set_err(out_err, @"Parakeet model directory is empty");
        return 1;
    }
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:model_dir];
        NSLock *lock = cue_parakeet_lock();
        [lock lock];
        CueParakeetEngineCache *cache = cue_ensure_loaded_locked(dir, out_err);
        [lock unlock];
        return (cache != nil) ? 0 : 2;
    }
}

void cue_macos_parakeet_unload(void) {
    @autoreleasepool {
        NSLock *lock = cue_parakeet_lock();
        [lock lock];
        gParakeetCache = nil;
        [lock unlock];
    }
}

void cue_macos_parakeet_free_string(char *ptr) {
    if (ptr != NULL) {
        free(ptr);
    }
}

int cue_macos_parakeet_transcribe_f32(
    const char *model_dir,
    const float *samples,
    size_t sample_count,
    char **out_text,
    char **out_err
) {
    if (out_text != NULL) {
        *out_text = NULL;
    }
    if (out_err != NULL) {
        *out_err = NULL;
    }
    if (model_dir == NULL || model_dir[0] == '\0') {
        cue_set_err(out_err, @"Parakeet model directory is empty");
        return 1;
    }
    if (samples == NULL || sample_count == 0) {
        if (out_text != NULL) {
            *out_text = strdup("");
        }
        return 0;
    }

    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:model_dir];
        NSLock *lock = cue_parakeet_lock();
        [lock lock];
        CueParakeetEngineCache *cache = cue_ensure_loaded_locked(dir, out_err);
        if (cache == nil) {
            [lock unlock];
            return 2;
        }

        NSMutableArray<NSString *> *chunkTexts = [NSMutableArray array];
        size_t offset = 0;
        BOOL ok = YES;
        while (offset < sample_count) {
            size_t remaining = sample_count - offset;
            int32_t chunkLen = (int32_t)MIN(remaining, (size_t)kParakeetChunkSamples);
            @autoreleasepool {
                NSMutableArray<NSNumber *> *chunkTokens = [NSMutableArray array];
                ok = cue_run_chunk(cache, samples + offset, chunkLen, chunkTokens, out_err);
                if (ok) {
                    NSString *chunkText = cue_decode_tokens(chunkTokens, cache.vocab, cache.blankId);
                    if (chunkText.length > 0) {
                        [chunkTexts addObject:chunkText];
                    }
                }
            }
            if (!ok) {
                break;
            }
            if (remaining <= (size_t)kParakeetChunkSamples) {
                break;
            }
            // Advance by 14 s so the next 15 s window overlaps the previous one by 1 s.
            offset += (size_t)(kParakeetChunkSamples - kParakeetChunkOverlapSamples);
        }

        NSString *text = ok ? cue_merge_overlapping_transcripts(chunkTexts) : nil;
        [lock unlock];

        if (!ok) {
            return 3;
        }
        if (out_text != NULL) {
            const char *utf8 = text != nil ? text.UTF8String : "";
            *out_text = strdup(utf8 != NULL ? utf8 : "");
        }
        return 0;
    }
}
