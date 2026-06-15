# Evaluation of Automatic Speech Recognition Models

## Purpose

The purpose of ASR evaluation is to measure how accurately and efficiently a
model converts spoken language into written text. Evaluation should reflect the
conditions in which the model will actually be used.

## Evaluation Dataset

The model should be evaluated on a separate test dataset that was not used
during training or model selection. The dataset should contain audio recordings
and accurate reference transcriptions.

The test data should represent relevant conditions, including:

- Different speakers and accents
- Male and female voices
- Quiet and noisy environments
- Short and long recordings
- Formal and conversational speech
- Different microphones and recording devices
- Languages, dialects, and code-switching when applicable

Speaker overlap between training and test data should be avoided because it can
produce misleadingly high results.

## Evaluation Process

The general evaluation process consists of the following steps:

1. Select a clean and independent test dataset.
2. Run the ASR model on every audio recording.
3. Save the predicted transcription for each recording.
4. Normalize the reference and predicted text consistently.
5. Compare each prediction with its reference transcription.
6. Calculate accuracy and efficiency metrics.
7. Analyze common errors and performance differences between data groups.

All models being compared should use the same dataset, text-normalization rules,
and evaluation settings.

## Text Normalization

Reference and predicted transcriptions should be normalized before comparison.
Possible normalization steps include:

- Converting text to a consistent letter case
- Applying Unicode normalization
- Removing or standardizing punctuation
- Removing unnecessary symbols
- Correcting repeated or irregular spaces
- Standardizing numbers and abbreviations

The same normalization procedure must be applied to both reference and
predicted text. Raw transcriptions should also be preserved for error analysis.

## Accuracy Metrics

### Word Error Rate

Word Error Rate, or WER, is the most common ASR evaluation metric. It measures
the number of substituted, deleted, and inserted words relative to the number
of words in the reference transcription.

A lower WER indicates better transcription accuracy. A WER of zero represents
a perfect transcription.

### Character Error Rate

Character Error Rate, or CER, measures errors at the character level. It is
particularly useful for languages where word boundaries may be unclear or
inconsistent.

Like WER, a lower CER indicates better performance.

### Additional Accuracy Measures

Other useful measures include:

- Sentence accuracy
- Language-identification accuracy
- Keyword recognition accuracy
- Named-entity accuracy
- Accuracy of numbers, dates, and technical terms
- Semantic similarity between the reference and prediction

WER and CER should be calculated across the complete test dataset rather than
averaging the score of each individual recording.

## Efficiency Metrics

An ASR model should also be evaluated for practical performance. Important
efficiency measures include:

- Total inference time
- Processing speed compared with audio duration
- Streaming response latency
- Number of recordings processed per unit of time
- CPU and GPU usage
- Memory consumption
- Model loading time

A model that processes one minute of audio in less than one minute is operating
faster than real time.

## Robustness Evaluation

Overall accuracy can hide weaknesses in specific conditions. Results should
therefore be analyzed separately for relevant groups, such as:

- Language or dialect
- Accent
- Speaker group
- Noise level
- Recording duration
- Audio quality
- Recording device
- Speech style
- Domain or subject area

This analysis shows whether the model performs consistently across different
users and environments.

## Error Analysis

Quantitative metrics show how often the model makes mistakes, but error analysis
explains why those mistakes occur. Common ASR error categories include:

- Similar-sounding words
- Missing words
- Unnecessary inserted words
- Names and technical terminology
- Numbers, dates, and abbreviations
- Accent and dialect differences
- Background noise and reverberation
- Overlapping speakers
- Long pauses or unclear speech
- Repeated or hallucinated text
- Incorrect language identification

Reviewing representative errors helps identify the most useful improvements for
the model and training data.

## Fair Model Comparison

Models should be compared under identical conditions. A fair comparison uses:

- The same test dataset
- The same reference transcriptions
- The same text-normalization procedure
- Consistent language information
- Comparable inference settings
- The same metric calculation method
- Comparable hardware for speed measurements

The evaluated model should be compared with a meaningful baseline, such as an
existing ASR system or the original model before fine-tuning.

## Reporting Results

The final evaluation report should include:

- Model name and version
- Dataset name and version
- Number and duration of test recordings
- Evaluated languages and speech conditions
- Text-normalization method
- Word Error Rate and Character Error Rate
- Results for important data groups
- Inference speed and latency
- Hardware and software environment
- Main error categories
- Limitations of the evaluation

Predictions and evaluation settings should be saved so the results can be
verified and reproduced.

## Summary

A complete ASR evaluation combines transcription accuracy, processing
efficiency, robustness analysis, and qualitative error analysis. The test data
must remain independent, and all compared models must be evaluated under the
same conditions. WER and CER provide the main accuracy measurements, while
latency, resource usage, and group-level analysis determine whether the model is
practical and reliable.
