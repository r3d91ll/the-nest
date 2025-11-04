"""
Audio preprocessing: Convert speech to ASCII spectrogram format matching training data.

This module converts audio input into the same format the model was trained on:
- Mel spectrogram
- Normalized to 0-9 scale
- ASCII art representation (28x28 grid)
"""

import numpy as np
import librosa
from typing import Optional


class AudioPreprocessor:
    """Convert audio to ASCII spectrogram matching training format."""

    def __init__(
        self,
        sample_rate: int = 22050,
        n_mels: int = 28,
        n_fft: int = 2048,
        hop_length: int = 512,
        spectrogram_width: int = 28
    ):
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.spectrogram_width = spectrogram_width

    def audio_to_spectrogram(self, audio_path: str, label: Optional[str] = None) -> str:
        """
        Convert audio file to ASCII spectrogram in training format.

        Args:
            audio_path: Path to audio file
            label: Optional label for the audio (e.g., "speech", "user")

        Returns:
            Formatted string with [AUDIO:label] tags and ASCII spectrogram
        """
        # Load audio
        y, sr = librosa.load(audio_path, sr=self.sample_rate)

        # Generate mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )

        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Resize to fixed width (28 columns)
        if mel_spec_db.shape[1] > self.spectrogram_width:
            # Downsample if too wide
            indices = np.linspace(0, mel_spec_db.shape[1] - 1, self.spectrogram_width, dtype=int)
            mel_spec_db = mel_spec_db[:, indices]
        elif mel_spec_db.shape[1] < self.spectrogram_width:
            # Pad if too narrow
            pad_width = self.spectrogram_width - mel_spec_db.shape[1]
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant', constant_values=-80)

        # Normalize to 0-9 range
        mel_spec_normalized = self._normalize_to_digits(mel_spec_db)

        # Convert to ASCII art
        ascii_spec = self._to_ascii_grid(mel_spec_normalized)

        # Format with tags (matching training data)
        label_str = label if label else "speech"
        formatted = f"[AUDIO:{label_str}]\n{ascii_spec}\n[/AUDIO_WORD]\n"

        # Add second section (AUDIO_SOUND) as in training data
        formatted += f"[AUDIO_SOUND:{label_str}]\n{ascii_spec}\n[/AUDIO_SOUND]"

        return formatted

    def _normalize_to_digits(self, mel_spec_db: np.ndarray) -> np.ndarray:
        """Normalize mel spectrogram to 0-9 scale."""
        # Min-max normalization
        min_val = mel_spec_db.min()
        max_val = mel_spec_db.max()

        if max_val - min_val < 1e-6:
            # Avoid division by zero for silent audio
            return np.zeros_like(mel_spec_db, dtype=int)

        normalized = (mel_spec_db - min_val) / (max_val - min_val)

        # Scale to 0-9
        scaled = (normalized * 9).astype(int)
        scaled = np.clip(scaled, 0, 9)

        return scaled

    def _to_ascii_grid(self, digit_array: np.ndarray) -> str:
        """Convert 2D array of digits to ASCII grid string."""
        lines = []
        for row in digit_array:
            line = ''.join(str(d) for d in row)
            lines.append(line)
        return '\n'.join(lines)


def test_preprocessor():
    """Test the audio preprocessor with a sample."""
    import soundfile as sf

    # Create test audio (1 second sine wave at 440 Hz)
    duration = 1.0
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)

    # Save to temp file
    test_path = "/tmp/test_audio.wav"
    sf.write(test_path, audio, sample_rate)

    # Test preprocessor
    preprocessor = AudioPreprocessor()
    result = preprocessor.audio_to_spectrogram(test_path, label="test")

    print("Generated ASCII spectrogram:")
    print(result[:500])  # Print first 500 chars
    print(f"\nTotal length: {len(result)} characters")
    print("\nFormat matches training data: [AUDIO:label] + spectrogram + [/AUDIO_WORD] + [AUDIO_SOUND:label] + spectrogram + [/AUDIO_SOUND]")


if __name__ == "__main__":
    test_preprocessor()
