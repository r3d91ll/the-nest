# Multimodal Voice Interface for BDH Model

**TRUE multimodal testing** - Tests what the model ACTUALLY learned, not external wrappers!

## What This Tests

This interface tests the model's **actual cross-modal learning capabilities**:

1. **Voice Input (Hearing)**: Your speech → mel spectrogram → ASCII art → model processes it
2. **Voice Output (Speaking)**: Model → ARPABET phonetics → synthesized speech
3. **Image Understanding**: Model can output/describe images
4. **Text Communication**: Standard conversation

**NOT** just wrapping the model in Whisper + TTS!

---

## Architecture

```
YOU SPEAK
    ↓
Audio → Mel Spectrogram → ASCII Art (28x28 grid)
    ↓
BDH Model (processes spectrograms as it was trained)
    ↓
Model Output Detection (text vs phonetics vs images)
    ↓
If Phonetics: ARPABET → eSpeak TTS → YOU HEAR
If Text: Display
If Images: Display description
```

---

## Installation

### 1. Python Dependencies

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate
pip install -r interfaces/multimodal_voice/requirements.txt
```

### 2. System Dependencies (for TTS)

```bash
# Install eSpeak for phonetics-to-speech synthesis
sudo apt-get update
sudo apt-get install espeak espeak-data libespeak-dev

# Test eSpeak installation
espeak "Hello world"
```

---

## Usage

### Basic Usage

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate

# Launch interface with a trained model
python -m interfaces.multimodal_voice.multimodal_interface \
    --checkpoint experiments/phase1_unified_convergence/runs/RUN_NAME/checkpoints/checkpoint_final.pt \
    --device cuda:0 \
    --port 7860
```

Then open: **http://localhost:7860**

### With Grokked Model (Phase 2)

```bash
python -m interfaces.multimodal_voice.multimodal_interface \
    --checkpoint experiments/phase2_grokking_study/runs/RUN_NAME/checkpoints/checkpoint_final.pt \
    --device cuda:1 \
    --port 7860
```

### Public Sharing

```bash
# Create public URL (accessible from anywhere)
python -m interfaces.multimodal_voice.multimodal_interface \
    --checkpoint path/to/checkpoint.pt \
    --share
```

---

## Interface Features

### Input Options

1. **🎤 Voice Input**: Click microphone button, speak, submit
   - Converts to ASCII spectrogram matching training format
   - Model processes as it learned during training

2. **💬 Text Input**: Type a message
   - Direct text prompt to model

### Output Display

1. **Raw Model Output**: Exact text the model generated
2. **Parsed Output**: Formatted display showing:
   - 🔊 Phonetics (if model outputs ARPABET)
   - 🖼️ Images (if model outputs [IMAGE:...] tags)
   - 🎵 Audio spectrograms (if model outputs [AUDIO:...] tags)
   - Plain text

3. **🔊 Voice Output**: If model generates phonetics, you'll hear synthesized speech

---

## Training Data Format Reference

The interface matches these training data formats:

### Audio Spectrograms
```
[AUDIO:dog]
7877777777776640000000000000
7877777777776540000000000000
...
[/AUDIO_WORD]
[AUDIO_SOUND:dog]
9999999999999999999999999999
...
[/AUDIO_SOUND]
```

### Phonetics
```
[PRONUNCIATION]
Word: HELLO
Phonetics: HH AH L OW
```

### Images
```
[IMAGE:000000123]
A cat sitting on a windowsill
```

---

## Testing Scenarios

### Scenario 1: Voice-to-Voice

1. Speak: "Hello"
2. Model should:
   - Process spectrogram
   - Generate response (text or phonetics)
   - If phonetics: Synthesize audio

**Tests**: Audio comprehension + phonetic generation

### Scenario 2: Cross-Modal Transfer

1. Speak: "Describe an image"
2. Model should:
   - Understand audio request
   - Generate image description with [IMAGE:...] tag

**Tests**: Audio → text → image understanding

### Scenario 3: Phonetic Learning

1. Text input: "How do you pronounce HELLO?"
2. Model should:
   - Output [PRONUNCIATION] + ARPABET phonemes
   - Synthesize audio automatically

**Tests**: Phonetic knowledge learned from CMUDict

---

## Comparing Convergence vs Grokking

Run the interface with both models to compare:

### Phase 1 (Convergence Only - 12-24 hours)
```bash
python -m interfaces.multimodal_voice.multimodal_interface \
    --checkpoint experiments/phase1_unified_convergence/runs/.../checkpoint_final.pt \
    --port 7860
```

### Phase 2 (Grokked - 7-10 days)
```bash
python -m interfaces.multimodal_voice.multimodal_interface \
    --checkpoint experiments/phase2_grokking_study/runs/.../checkpoint_final.pt \
    --port 7861  # Different port
```

**Expected differences:**
- Grokked model should show better cross-modal transfer
- Grokked model may generate more coherent phonetics
- Convergence model may be faster but less generalizable

---

## Troubleshooting

### eSpeak not found
```bash
sudo apt-get install espeak
espeak --version  # Should show version number
```

### No audio output
- Check if model actually generated phonetics (check "Raw Model Output")
- If no phonetics, model might not have learned pronunciation yet
- Try explicit prompt: "Give me the pronunciation of WORLD"

### Model loading errors
- Check checkpoint path is correct
- Ensure checkpoint contains 'model_state_dict' and 'config'
- Verify model was trained with InstrumentedBDH architecture

### Port already in use
```bash
# Use different port
--port 7861
```

---

## Architecture Details

### Audio Preprocessing (`audio_preprocessor.py`)

- Sample rate: 22,050 Hz
- Mel spectrogram: 28 mel bins
- Normalized to 0-9 scale
- Output: 28x28 ASCII grid (matching training)

### Output Parser (`output_parser.py`)

- Detects: text, phonetics, images, audio, or mixed
- Regex patterns match training data format
- Extracts structured data for rendering

### Phonetics Synthesizer (`phonetics_synthesizer.py`)

- ARPABET → eSpeak phoneme mapping
- Stress markers removed for synthesis
- Fallback to text mode if phoneme synthesis fails

---

## Future Enhancements

- [ ] Real-time streaming (continuous conversation)
- [ ] Image generation display (if model outputs pixel art)
- [ ] Multiple voice profiles for synthesis
- [ ] Conversation history tracking
- [ ] Recording/replay feature for testing

---

## Files

```
interfaces/multimodal_voice/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── multimodal_interface.py      # Main Gradio interface
├── audio_preprocessor.py        # Speech → spectrogram
├── output_parser.py             # Parse model output types
└── phonetics_synthesizer.py     # ARPABET → speech
```

---

## Research Implications

This interface enables **objective testing** of:

1. **Cross-modal alignment**: Does the model connect audio ↔ text ↔ images?
2. **Phonetic learning**: Did the model learn text → pronunciation mapping?
3. **Grokking benefit**: Do grokked models show better generalization?
4. **ROI analysis**: Is 7-10 days of grokking training worth it vs 12-24 hours convergence?

**Publication-ready** if results show significant differences!

---

## Example Session

```
USER (speaking): "Hello, how are you?"
    → Converted to spectrogram
    → Model processes audio input

MODEL OUTPUT: "I am well! Would you like to hear how to pronounce HELLO?"
    → Displays text

USER (text): "Yes please"

MODEL OUTPUT:
[PRONUNCIATION]
Word: HELLO
Phonetics: HH AH L OW
    → Interface synthesizes: "HH AH L OW" to audio
    → YOU HEAR: Model speaking the pronunciation
```

This demonstrates TRUE multimodal learning!
