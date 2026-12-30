#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#import <Speech/Speech.h>
#include <stdlib.h>
#include <string.h>

// Authorization status codes shared with Rust:
// 0 = NotDetermined, 1 = Restricted, 2 = Denied, 3 = Authorized
int cue_apple_mic_auth_status(void) {
    @autoreleasepool {
        AVAuthorizationStatus status =
            [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        switch (status) {
            case AVAuthorizationStatusNotDetermined:
                return 0;
            case AVAuthorizationStatusRestricted:
                return 1;
            case AVAuthorizationStatusDenied:
                return 2;
            case AVAuthorizationStatusAuthorized:
                return 3;
            default:
                return 0;
        }
    }
}

// 0 = NotDetermined, 1 = Denied, 2 = Restricted, 3 = Authorized
int cue_apple_speech_auth_status(void) {
    @autoreleasepool {
        SFSpeechRecognizerAuthorizationStatus status =
            [SFSpeechRecognizer authorizationStatus];
        switch (status) {
            case SFSpeechRecognizerAuthorizationStatusNotDetermined:
                return 0;
            case SFSpeechRecognizerAuthorizationStatusDenied:
                return 1;
            case SFSpeechRecognizerAuthorizationStatusRestricted:
                return 2;
            case SFSpeechRecognizerAuthorizationStatusAuthorized:
                return 3;
            default:
                return 0;
        }
    }
}

static SFSpeechRecognizer *cue_create_recognizer(const char *locale_id) {
    SFSpeechRecognizer *recognizer = nil;
    if (locale_id != NULL && locale_id[0] != '\0') {
        NSString *locStr = [NSString stringWithUTF8String:locale_id];
        if (locStr.length > 0) {
            // Map bare "en" to "en-US" so on-device English models are preferred.
            if ([locStr caseInsensitiveCompare:@"en"] == NSOrderedSame) {
                locStr = @"en-US";
            }
            NSLocale *locale = [NSLocale localeWithLocaleIdentifier:locStr];
            if (locale != nil) {
                recognizer = [[SFSpeechRecognizer alloc] initWithLocale:locale];
            }
        }
    }
    if (recognizer == nil) {
        recognizer = [[SFSpeechRecognizer alloc] initWithLocale:[NSLocale currentLocale]];
    }
    if (recognizer == nil) {
        recognizer =
            [[SFSpeechRecognizer alloc] initWithLocale:[NSLocale localeWithLocaleIdentifier:@"en-US"]];
    }
    return recognizer;
}

static BOOL cue_has_speech_usage_description(void) {
    id desc = [[NSBundle mainBundle] objectForInfoDictionaryKey:@"NSSpeechRecognitionUsageDescription"];
    return (desc != nil && [desc isKindOfClass:[NSString class]] && [(NSString *)desc length] > 0);
}

static BOOL cue_is_no_speech_error(NSError *error) {
    if (error == nil) {
        return NO;
    }
    // Apple Speech / Assistant error codes for silence / no speech detected:
    // 1110 = kAFAssistantErrorDomain "No speech detected"
    // 203  = retry / no speech in audio
    // 216  = recognition cancelled / empty audio
    if (error.code == 1110 || error.code == 203 || error.code == 216) {
        return YES;
    }
    NSString *desc = error.localizedDescription.lowercaseString;
    if (desc != nil &&
        ([desc containsString:@"no speech"] || [desc containsString:@"empty"])) {
        return YES;
    }
    return NO;
}

int cue_apple_speech_is_available(const char *locale_id) {
    @autoreleasepool {
        SFSpeechRecognizerAuthorizationStatus status =
            [SFSpeechRecognizer authorizationStatus];
        if (status == SFSpeechRecognizerAuthorizationStatusDenied ||
            status == SFSpeechRecognizerAuthorizationStatusRestricted) {
            return 0;
        }
        SFSpeechRecognizer *recognizer = cue_create_recognizer(locale_id);
        if (recognizer == nil) {
            return 0;
        }
        return (recognizer.isAvailable || recognizer.supportsOnDeviceRecognition) ? 1 : 0;
    }
}

void cue_apple_speech_free_string(char *ptr) {
    if (ptr != NULL) {
        free(ptr);
    }
}

// Return codes:
// 0 = success (out_text populated, may be empty string for silence)
// 1 = invalid arguments / unavailable recognizer
// 2 = permission denied or restricted
// 3 = timeout
// 4 = recognition error
int cue_apple_speech_transcribe_wav(
    const char *wav_path,
    const char *locale_id,
    int timeout_ms,
    char **out_text,
    char **out_err
) {
    if (out_text != NULL) {
        *out_text = NULL;
    }
    if (out_err != NULL) {
        *out_err = NULL;
    }
    if (wav_path == NULL || wav_path[0] == '\0') {
        if (out_err != NULL) {
            *out_err = strdup("WAV path is empty");
        }
        return 1;
    }

    @autoreleasepool {
        SFSpeechRecognizerAuthorizationStatus authStatus =
            [SFSpeechRecognizer authorizationStatus];
        if (authStatus == SFSpeechRecognizerAuthorizationStatusDenied ||
            authStatus == SFSpeechRecognizerAuthorizationStatusRestricted) {
            if (out_err != NULL) {
                *out_err = strdup(
                    "macOS Speech Recognition permission denied. Enable Aere Cue in System Settings > Privacy & Security > Speech Recognition."
                );
            }
            return 2;
        }

        SFSpeechRecognizer *recognizer = cue_create_recognizer(locale_id);
        if (recognizer == nil) {
            if (out_err != NULL) {
                *out_err = strdup("Apple SFSpeechRecognizer is unavailable for this locale");
            }
            return 1;
        }

        // Only request authorization explicitly when on-device recognition is unavailable
        // and the host bundle declares NSSpeechRecognitionUsageDescription (prevents TCC
        // abort in unbundled CLI/test processes).
        if (authStatus == SFSpeechRecognizerAuthorizationStatusNotDetermined &&
            !recognizer.supportsOnDeviceRecognition &&
            cue_has_speech_usage_description()) {
            dispatch_semaphore_t authSem = dispatch_semaphore_create(0);
            __block SFSpeechRecognizerAuthorizationStatus newStatus = authStatus;
            [SFSpeechRecognizer requestAuthorization:^(SFSpeechRecognizerAuthorizationStatus s) {
                newStatus = s;
                dispatch_semaphore_signal(authSem);
            }];
            dispatch_semaphore_wait(authSem, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
            if (newStatus == SFSpeechRecognizerAuthorizationStatusDenied ||
                newStatus == SFSpeechRecognizerAuthorizationStatusRestricted) {
                if (out_err != NULL) {
                    *out_err = strdup(
                        "macOS Speech Recognition permission denied. Enable Aere Cue in System Settings > Privacy & Security > Speech Recognition."
                    );
                }
                return 2;
            }
        }

        if (!recognizer.isAvailable && !recognizer.supportsOnDeviceRecognition) {
            if (out_err != NULL) {
                *out_err = strdup("Apple Speech Recognition service is currently unavailable");
            }
            return 1;
        }

        // Use a dedicated background NSOperationQueue so completion callbacks never
        // deadlock waiting on the main thread's run loop.
        NSOperationQueue *bgQueue = [[NSOperationQueue alloc] init];
        bgQueue.maxConcurrentOperationCount = 1;
        recognizer.queue = bgQueue;

        NSString *nsPath = [NSString stringWithUTF8String:wav_path];
        NSURL *url = [NSURL fileURLWithPath:nsPath];
        SFSpeechURLRecognitionRequest *request =
            [[SFSpeechURLRecognitionRequest alloc] initWithURL:url];
        if (request == nil) {
            if (out_err != NULL) {
                *out_err = strdup("Failed to create SFSpeechURLRecognitionRequest");
            }
            return 1;
        }
        request.shouldReportPartialResults = NO;
        if (recognizer.supportsOnDeviceRecognition) {
            request.requiresOnDeviceRecognition = YES;
        }

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block NSString *finalText = nil;
        __block NSError *finalError = nil;
        __block BOOL finished = NO;

        SFSpeechRecognitionTask *task =
            [recognizer recognitionTaskWithRequest:request
                                     resultHandler:^(SFSpeechRecognitionResult *result, NSError *error) {
                if (finished) {
                    return;
                }
                if (result != nil && result.isFinal) {
                    finished = YES;
                    finalText = [result.bestTranscription.formattedString copy];
                    dispatch_semaphore_signal(sem);
                } else if (error != nil) {
                    finished = YES;
                    finalError = error;
                    dispatch_semaphore_signal(sem);
                }
            }];

        int64_t waitMs = timeout_ms > 0 ? (int64_t)timeout_ms : 30000;
        long timedOut = dispatch_semaphore_wait(
            sem,
            dispatch_time(DISPATCH_TIME_NOW, waitMs * NSEC_PER_MSEC)
        );
        if (timedOut != 0) {
            finished = YES;
            [task cancel];
            if (out_err != NULL) {
                *out_err = strdup("Apple Speech Recognition timed out");
            }
            return 3;
        }

        if (finalError != nil) {
            if (cue_is_no_speech_error(finalError)) {
                if (out_text != NULL) {
                    *out_text = strdup("");
                }
                return 0;
            }
            if (out_err != NULL) {
                NSString *msg = finalError.localizedDescription ?: @"Apple Speech Recognition failed";
                *out_err = strdup(msg.UTF8String);
            }
            return 4;
        }

        if (out_text != NULL) {
            const char *utf8 = finalText != nil ? finalText.UTF8String : "";
            *out_text = strdup(utf8 != NULL ? utf8 : "");
        }
        return 0;
    }
}
