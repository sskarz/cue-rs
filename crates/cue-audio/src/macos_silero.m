// Native CoreML runner for the FluidAudio / Silero VAD unified 256 ms bundle
// (`silero-vad-unified-256ms-v6.2.1.mlmodelc`).
//
// Model contract (from the bundle's metadata.json / model.mil):
//   audio_input  [1, 4160] = 64-sample context prefix + 4096-sample (256 ms) chunk
//   hidden_state [1, 128]  LSTM hidden state (carried across chunks)
//   cell_state   [1, 128]  LSTM cell state   (carried across chunks)
//   -> vad_output [1, 1, 1] speech probability
//   -> new_hidden_state / new_cell_state [1, 128]
//
// The runner keeps the LSTM state and the 64-sample context tail internally so
// callers only feed consecutive 16 kHz mono chunks.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const NSInteger kCueSileroInputSamples = 4160;
static const NSInteger kCueSileroChunkSamples = 4096;
static const NSInteger kCueSileroContextSamples = 64;
static const NSInteger kCueSileroStateSize = 128;

@interface CueSileroRunner : NSObject
@property (nonatomic, strong) MLModel *model;
@property (nonatomic, strong) MLMultiArray *audioInput;
@property (nonatomic, strong) MLMultiArray *hiddenState;
@property (nonatomic, strong) MLMultiArray *cellState;
@property (nonatomic, strong) NSLock *lock;
@property (nonatomic, assign) BOOL failed;
@end

@implementation CueSileroRunner
@end

static void cue_silero_set_err(char **out_err, NSString *msg) {
    if (out_err == NULL) {
        return;
    }
    const char *utf8 = msg != nil ? msg.UTF8String : "Silero CoreML error";
    *out_err = strdup(utf8 != NULL ? utf8 : "Silero CoreML error");
}

static MLModel *cue_silero_load_model(NSString *bundlePath, NSError **outErr) {
    NSURL *url = [NSURL fileURLWithPath:bundlePath];
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSError *err = nil;
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
    if (model == nil) {
        // Some environments / simulators cannot use the Neural Engine; retry on CPU only.
        MLModelConfiguration *cpuCfg = [[MLModelConfiguration alloc] init];
        cpuCfg.computeUnits = MLComputeUnitsCPUOnly;
        NSError *cpuErr = nil;
        model = [MLModel modelWithContentsOfURL:url configuration:cpuCfg error:&cpuErr];
        if (model == nil && outErr != NULL) {
            *outErr = cpuErr ?: err;
        }
    }
    return model;
}

int cue_macos_silero_bundle_valid(const char *bundle_path) {
    if (bundle_path == NULL || bundle_path[0] == '\0') {
        return 0;
    }
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:bundle_path];
        BOOL isDir = NO;
        NSFileManager *fm = [NSFileManager defaultManager];
        if (![fm fileExistsAtPath:dir isDirectory:&isDir] || !isDir) {
            return 0;
        }
        return [fm fileExistsAtPath:[dir stringByAppendingPathComponent:@"coremldata.bin"]] ? 1 : 0;
    }
}

void *cue_macos_silero_create(const char *bundle_path, char **out_err) {
    if (out_err != NULL) {
        *out_err = NULL;
    }
    if (bundle_path == NULL || bundle_path[0] == '\0') {
        cue_silero_set_err(out_err, @"Silero model bundle path is empty");
        return NULL;
    }
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:bundle_path];
        if (cue_macos_silero_bundle_valid(bundle_path) == 0) {
            cue_silero_set_err(out_err, [NSString stringWithFormat:@"Invalid Silero CoreML bundle at %@", dir]);
            return NULL;
        }
        NSError *err = nil;
        MLModel *model = cue_silero_load_model(dir, &err);
        if (model == nil) {
            cue_silero_set_err(out_err, err.localizedDescription ?: @"Failed to load Silero CoreML model");
            return NULL;
        }
        // Validate the bundle interface so an older/incompatible Silero bundle gracefully falls
        // back to the built-in heuristic instead of failing every audio chunk at runtime.
        MLModelDescription *desc = model.modelDescription;
        MLFeatureDescription *aDesc = desc.inputDescriptionsByName[@"audio_input"];
        MLFeatureDescription *hDesc = desc.inputDescriptionsByName[@"hidden_state"];
        MLFeatureDescription *cDesc = desc.inputDescriptionsByName[@"cell_state"];
        MLFeatureDescription *vDesc = desc.outputDescriptionsByName[@"vad_output"];
        MLFeatureDescription *nhDesc = desc.outputDescriptionsByName[@"new_hidden_state"];
        MLFeatureDescription *ncDesc = desc.outputDescriptionsByName[@"new_cell_state"];
        BOOL shapesOk = (aDesc.type == MLFeatureTypeMultiArray &&
                         hDesc.type == MLFeatureTypeMultiArray &&
                         cDesc.type == MLFeatureTypeMultiArray &&
                         vDesc.type == MLFeatureTypeMultiArray &&
                         nhDesc.type == MLFeatureTypeMultiArray &&
                         ncDesc.type == MLFeatureTypeMultiArray);
        if (shapesOk) {
            NSArray<NSNumber *> *as = aDesc.multiArrayConstraint.shape;
            NSArray<NSNumber *> *hs = hDesc.multiArrayConstraint.shape;
            NSArray<NSNumber *> *cs = cDesc.multiArrayConstraint.shape;
            shapesOk = (as.count == 2 && as[0].integerValue == 1 && as[1].integerValue == kCueSileroInputSamples &&
                        hs.count == 2 && hs[0].integerValue == 1 && hs[1].integerValue == kCueSileroStateSize &&
                        cs.count == 2 && cs[0].integerValue == 1 && cs[1].integerValue == kCueSileroStateSize);
        }
        if (!shapesOk) {
            cue_silero_set_err(out_err, [NSString stringWithFormat:@"Incompatible Silero CoreML bundle interface at %@", dir]);
            return NULL;
        }
        MLMultiArray *audio = [[MLMultiArray alloc]
            initWithShape:@[@1, @(kCueSileroInputSamples)]
                 dataType:MLMultiArrayDataTypeFloat32
                    error:&err];
        MLMultiArray *hidden = [[MLMultiArray alloc]
            initWithShape:@[@1, @(kCueSileroStateSize)]
                 dataType:MLMultiArrayDataTypeFloat32
                    error:&err];
        MLMultiArray *cell = [[MLMultiArray alloc]
            initWithShape:@[@1, @(kCueSileroStateSize)]
                 dataType:MLMultiArrayDataTypeFloat32
                    error:&err];
        if (audio == nil || hidden == nil || cell == nil) {
            cue_silero_set_err(out_err, err.localizedDescription ?: @"Failed to allocate Silero CoreML state");
            return NULL;
        }
        memset(hidden.dataPointer, 0, (size_t)kCueSileroStateSize * sizeof(float));
        memset(cell.dataPointer, 0, (size_t)kCueSileroStateSize * sizeof(float));
        memset(audio.dataPointer, 0, (size_t)kCueSileroInputSamples * sizeof(float));

        CueSileroRunner *runner = [[CueSileroRunner alloc] init];
        runner.model = model;
        runner.audioInput = audio;
        runner.hiddenState = hidden;
        runner.cellState = cell;
        runner.lock = [[NSLock alloc] init];
        runner.failed = NO;
        return (__bridge_retained void *)runner;
    }
}

void cue_macos_silero_destroy(void *handle) {
    if (handle == NULL) {
        return;
    }
    @autoreleasepool {
        CueSileroRunner *runner = (__bridge_transfer CueSileroRunner *)handle;
        runner.model = nil;
        runner.audioInput = nil;
        runner.hiddenState = nil;
        runner.cellState = nil;
        runner.lock = nil;
    }
}

void cue_macos_silero_reset(void *handle) {
    if (handle == NULL) {
        return;
    }
    @autoreleasepool {
        CueSileroRunner *runner = (__bridge CueSileroRunner *)handle;
        [runner.lock lock];
        float *audioPtr = (float *)runner.audioInput.dataPointer;
        float *hiddenPtr = (float *)runner.hiddenState.dataPointer;
        float *cellPtr = (float *)runner.cellState.dataPointer;
        memset(audioPtr, 0, (size_t)kCueSileroInputSamples * sizeof(float));
        memset(hiddenPtr, 0, (size_t)kCueSileroStateSize * sizeof(float));
        memset(cellPtr, 0, (size_t)kCueSileroStateSize * sizeof(float));
        runner.failed = NO;
        [runner.lock unlock];
    }
}

// Run one 256 ms chunk (up to 4096 samples; shorter chunks are zero-padded) with the
// carried 64-sample context + LSTM state. Returns 0 on success with the probability in
// `out_prob`, non-zero on failure.
int cue_macos_silero_score(
    void *handle,
    const float *samples,
    size_t sample_count,
    float *out_prob,
    char **out_err
) {
    if (out_err != NULL) {
        *out_err = NULL;
    }
    if (handle == NULL) {
        cue_silero_set_err(out_err, @"Silero runner handle is null");
        return 1;
    }
    if (out_prob == NULL) {
        cue_silero_set_err(out_err, @"Silero probability output pointer is null");
        return 1;
    }
    *out_prob = 0.0f;
    if (samples == NULL || sample_count == 0) {
        return 0;
    }
    @autoreleasepool {
        CueSileroRunner *runner = (__bridge CueSileroRunner *)handle;
        [runner.lock lock];
        if (runner.failed) {
            [runner.lock unlock];
            cue_silero_set_err(out_err, @"Silero CoreML runner is in a failed state");
            return 1;
        }
        NSInteger take = (NSInteger)MIN(sample_count, (size_t)kCueSileroChunkSamples);
        float *audioPtr = (float *)runner.audioInput.dataPointer;
        // [0, 64) already holds the tail of the previous chunk (or zeros on the first chunk).
        for (NSInteger i = 0; i < take; i++) {
            float v = samples[i];
            if (!isfinite(v)) {
                v = 0.0f;
            }
            audioPtr[kCueSileroContextSamples + i] = v;
        }
        for (NSInteger i = take; i < kCueSileroChunkSamples; i++) {
            audioPtr[kCueSileroContextSamples + i] = 0.0f;
        }

        NSError *err = nil;
        MLDictionaryFeatureProvider *input = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{
                @"audio_input": runner.audioInput,
                @"hidden_state": runner.hiddenState,
                @"cell_state": runner.cellState,
            }
                             error:&err];
        if (input == nil) {
            runner.failed = YES;
            [runner.lock unlock];
            cue_silero_set_err(out_err, err.localizedDescription ?: @"Failed to build Silero CoreML input");
            return 1;
        }
        id<MLFeatureProvider> output = [runner.model predictionFromFeatures:input error:&err];
        if (output == nil) {
            runner.failed = YES;
            [runner.lock unlock];
            cue_silero_set_err(out_err, [NSString stringWithFormat:@"Silero CoreML prediction failed: %@", err.localizedDescription]);
            return 1;
        }
        MLMultiArray *vad = [output featureValueForName:@"vad_output"].multiArrayValue;
        MLMultiArray *hiddenNext = [output featureValueForName:@"new_hidden_state"].multiArrayValue;
        MLMultiArray *cellNext = [output featureValueForName:@"new_cell_state"].multiArrayValue;
        if (vad == nil || hiddenNext == nil || cellNext == nil) {
            runner.failed = YES;
            [runner.lock unlock];
            cue_silero_set_err(out_err, @"Silero CoreML output missing vad_output / states");
            return 1;
        }
        float prob = 0.0f;
        if (vad.dataType == MLMultiArrayDataTypeFloat32) {
            prob = ((const float *)vad.dataPointer)[0];
        } else {
            prob = [vad[0] floatValue];
        }
        if (!isfinite(prob)) {
            prob = 0.0f;
        }
        *out_prob = prob;

        float *hiddenPtr = (float *)runner.hiddenState.dataPointer;
        float *cellPtr = (float *)runner.cellState.dataPointer;
        if (hiddenNext.dataType == MLMultiArrayDataTypeFloat32) {
            memcpy(hiddenPtr, hiddenNext.dataPointer, (size_t)kCueSileroStateSize * sizeof(float));
        } else {
            for (NSInteger i = 0; i < kCueSileroStateSize; i++) {
                hiddenPtr[i] = [hiddenNext[i] floatValue];
            }
        }
        if (cellNext.dataType == MLMultiArrayDataTypeFloat32) {
            memcpy(cellPtr, cellNext.dataPointer, (size_t)kCueSileroStateSize * sizeof(float));
        } else {
            for (NSInteger i = 0; i < kCueSileroStateSize; i++) {
                cellPtr[i] = [cellNext[i] floatValue];
            }
        }

        // Shift the last 64 samples of this chunk into the context prefix for the next chunk.
        if (take == kCueSileroChunkSamples) {
            memmove(audioPtr, audioPtr + kCueSileroChunkSamples, (size_t)kCueSileroContextSamples * sizeof(float));
        } else {
            // Short final chunk: the tail is zero-padded, so context becomes zeros.
            memset(audioPtr, 0, (size_t)kCueSileroContextSamples * sizeof(float));
        }
        [runner.lock unlock];
        return 0;
    }
}

// Fast-onset "peek": score a 256 ms window ending at the newest samples from a fresh LSTM state
// without mutating the streaming state. Used to confirm speech onset within ~30-60 ms instead of
// waiting for the next aligned 256 ms chunk boundary. On noise, fresh-state probabilities stay
// well below threshold; on speech they exceed 0.35 after ~30-40 ms.
int cue_macos_silero_peek(
    void *handle,
    const float *samples,
    size_t sample_count,
    float *out_prob,
    char **out_err
) {
    if (out_err != NULL) {
        *out_err = NULL;
    }
    if (handle == NULL) {
        cue_silero_set_err(out_err, @"Silero runner handle is null");
        return 1;
    }
    if (out_prob == NULL) {
        cue_silero_set_err(out_err, @"Silero probability output pointer is null");
        return 1;
    }
    *out_prob = 0.0f;
    if (samples == NULL || sample_count == 0) {
        return 0;
    }
    @autoreleasepool {
        CueSileroRunner *runner = (__bridge CueSileroRunner *)handle;
        [runner.lock lock];
        if (runner.failed) {
            [runner.lock unlock];
            cue_silero_set_err(out_err, @"Silero CoreML runner is in a failed state");
            return 1;
        }
        float *audioPtr = (float *)runner.audioInput.dataPointer;
        float *hiddenPtr = (float *)runner.hiddenState.dataPointer;
        float *cellPtr = (float *)runner.cellState.dataPointer;
        float savedHidden[128];
        float savedCell[128];
        float savedContext[64];
        memcpy(savedHidden, hiddenPtr, sizeof(savedHidden));
        memcpy(savedCell, cellPtr, sizeof(savedCell));
        memcpy(savedContext, audioPtr, sizeof(savedContext));

        memset(hiddenPtr, 0, (size_t)kCueSileroStateSize * sizeof(float));
        memset(cellPtr, 0, (size_t)kCueSileroStateSize * sizeof(float));
        memset(audioPtr, 0, (size_t)kCueSileroInputSamples * sizeof(float));
        NSInteger take = (NSInteger)MIN(sample_count, (size_t)kCueSileroChunkSamples);
        const float *src = samples + (sample_count - (size_t)take);
        NSInteger base = kCueSileroContextSamples + (kCueSileroChunkSamples - take);
        for (NSInteger i = 0; i < take; i++) {
            float v = src[i];
            audioPtr[base + i] = isfinite(v) ? v : 0.0f;
        }

        NSError *err = nil;
        MLDictionaryFeatureProvider *input = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{
                @"audio_input": runner.audioInput,
                @"hidden_state": runner.hiddenState,
                @"cell_state": runner.cellState,
            }
                             error:&err];
        id<MLFeatureProvider> output = input != nil
            ? [runner.model predictionFromFeatures:input error:&err]
            : nil;
        MLMultiArray *vad = output != nil
            ? [output featureValueForName:@"vad_output"].multiArrayValue
            : nil;
        float prob = 0.0f;
        if (vad != nil) {
            if (vad.dataType == MLMultiArrayDataTypeFloat32) {
                prob = ((const float *)vad.dataPointer)[0];
            } else {
                prob = [vad[0] floatValue];
            }
            if (!isfinite(prob)) {
                prob = 0.0f;
            }
        }
        // Always restore streaming state so the aligned chunk pipeline is unaffected.
        memcpy(hiddenPtr, savedHidden, sizeof(savedHidden));
        memcpy(cellPtr, savedCell, sizeof(savedCell));
        memcpy(audioPtr, savedContext, sizeof(savedContext));
        [runner.lock unlock];

        if (vad == nil) {
            cue_silero_set_err(out_err, err.localizedDescription ?: @"Silero CoreML peek failed");
            return 1;
        }
        *out_prob = prob;
        return 0;
    }
}

void cue_macos_silero_free_string(char *ptr) {
    if (ptr != NULL) {
        free(ptr);
    }
}
