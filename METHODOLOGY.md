# Data Collection and Methodology

## Data Collection and Preparation

The Bengali speech data were obtained from the Mozilla Common Voice Scripted Speech Corpus 25.0. Only the validated portion of the dataset was used, consisting of 44,733 audio clips and approximately 54.31 hours of speech. Each recording was paired with its corresponding Bengali transcription.

The audio recordings were converted to mono and resampled to 16 kHz to meet the input requirements of Qwen3-ASR. The Bengali transcripts were normalized to reduce inconsistencies caused by Unicode variations, punctuation, symbols, and irregular spacing. Unicode normalization was applied, unnecessary punctuation and symbols were removed or standardized, and repeated whitespace was collapsed. The processed samples were then stored as audio-text pairs in JSONL format.

## Methodology

The pretrained Qwen3-ASR-1.7B model was adapted for Bengali automatic speech recognition using supervised fine-tuning. Each training sample contained a 16 kHz audio recording and its normalized Bengali transcription. The samples were formatted using the model's conversational template, where the audio was provided as the user input and the corresponding transcription was treated as the target output. Tokens associated with the system prompt and input prefix were masked during loss calculation so that the model was optimized only on the transcription tokens.

Audio augmentation was applied during training to improve robustness under diverse acoustic and recording conditions. Following the [TorchAudio audio augmentation workflow](https://docs.pytorch.org/audio/stable/tutorials/audio_data_augmentation_tutorial.html), the augmentation pipeline included additive background noise at different signal-to-noise ratios, room reverberation using room impulse responses, filtering and audio effects, and codec or communication-channel distortion. These transformations were applied only to the training data, while the validation and test recordings remained unchanged.

Parameter-efficient fine-tuning (PEFT) was employed using Low-Rank Adaptation (LoRA). Instead of updating all parameters of Qwen3-ASR, the original pretrained weights were frozen, and trainable low-rank matrices were introduced into selected model layers. This substantially reduced the number of trainable parameters, GPU memory consumption, training cost, and checkpoint size while preserving the knowledge learned during pretraining.

Training was performed using mixed-precision computation, gradient accumulation, a linear learning-rate schedule, and a warm-up period. Performance was evaluated using word error rate (WER) and character error rate (CER). Before metric calculation, both reference and predicted transcripts underwent the same Unicode, punctuation, symbol, and whitespace normalization procedure.

## References

- [Mozilla Common Voice Scripted Speech 25.0 - Bengali](https://mozilladatacollective.com/datasets/cmn3ipo8b00ejmi079e8upl2k)
- [TorchAudio Audio Data Augmentation](https://docs.pytorch.org/audio/stable/tutorials/audio_data_augmentation_tutorial.html)
- [Hugging Face PEFT](https://huggingface.co/docs/peft/main/quicktour)
