#!/usr/bin/env python3
"""
Multimodal Data Processing Pipeline

Extracts downloaded archives and creates rich multimodal training samples:
- Image + Spoken Word + Environmental Sound (Stage 1)
- Image + Spoken Word + Environmental Sound + Text (Stage 2)
- Text-heavy with multimodal reinforcement (Stage 3)

All data encoded as ARC-style text grids for BDH training.
"""

import json
import os
import sys
import zipfile
import tarfile
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
from PIL import Image
from tqdm import tqdm
import librosa

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Directories
DOWNLOADS_DIR = PROJECT_ROOT / "data" / "downloads"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(exist_ok=True, parents=True)


class ArchiveExtractor:
    """Extract downloaded archives in parallel"""

    def __init__(self):
        self.coco_dir = DOWNLOADS_DIR / "coco"
        self.librispeech_dir = DOWNLOADS_DIR / "librispeech"
        self.extracted_coco = PROCESSED_DIR / "coco_extracted"
        self.extracted_librispeech = PROCESSED_DIR / "librispeech_extracted"

    def extract_coco(self) -> Dict:
        """Extract COCO train2017.zip and annotations"""
        print("\n📦 Extracting COCO train2017...")

        images_zip = self.coco_dir / "train2017.zip"
        annotations_zip = self.coco_dir / "annotations_trainval2017.zip"

        self.extracted_coco.mkdir(exist_ok=True, parents=True)

        # Extract images (this will take a while - 19GB)
        print("  Extracting images (19GB, ~5-10 minutes)...")
        with zipfile.ZipFile(images_zip, 'r') as zip_ref:
            zip_ref.extractall(self.extracted_coco)

        # Extract annotations
        print("  Extracting annotations...")
        with zipfile.ZipFile(annotations_zip, 'r') as zip_ref:
            zip_ref.extractall(self.extracted_coco)

        # Count extracted images
        image_dir = self.extracted_coco / "train2017"
        num_images = len(list(image_dir.glob("*.jpg")))

        print(f"✅ COCO extracted: {num_images} images")

        return {
            'status': 'success',
            'images': num_images,
            'image_dir': str(image_dir),
            'annotations': str(self.extracted_coco / "annotations")
        }

    def extract_librispeech(self) -> Dict:
        """Extract LibriSpeech train-clean-100.tar.gz"""
        print("\n📦 Extracting LibriSpeech train-clean-100...")

        tarball = self.librispeech_dir / "train-clean-100.tar.gz"
        self.extracted_librispeech.mkdir(exist_ok=True, parents=True)

        print("  Extracting (6GB, ~2-5 minutes)...")
        with tarfile.open(tarball, 'r:gz') as tar_ref:
            tar_ref.extractall(self.extracted_librispeech)

        # Count extracted audio files
        audio_files = list(self.extracted_librispeech.glob("**/*.flac"))

        print(f"✅ LibriSpeech extracted: {len(audio_files)} audio files")

        return {
            'status': 'success',
            'audio_files': len(audio_files),
            'root_dir': str(self.extracted_librispeech)
        }

    def extract_all(self) -> Dict:
        """Extract all archives in parallel"""
        print("="*80)
        print("📦 EXTRACTING DOWNLOADED ARCHIVES")
        print("="*80)

        # Check if already extracted
        if (self.extracted_coco / "train2017").exists():
            print("⚠️  COCO already extracted, skipping...")
            coco_result = {'status': 'skipped', 'reason': 'already extracted'}
        else:
            coco_result = self.extract_coco()

        if (self.extracted_librispeech / "LibriSpeech").exists():
            print("⚠️  LibriSpeech already extracted, skipping...")
            librispeech_result = {'status': 'skipped', 'reason': 'already extracted'}
        else:
            librispeech_result = self.extract_librispeech()

        return {
            'coco': coco_result,
            'librispeech': librispeech_result
        }


class ImageEncoder:
    """Encode images to ARC-style text grids"""

    def __init__(self, target_size: Tuple[int, int] = (28, 28)):
        self.target_size = target_size

    def encode_image(self, image_path: Path) -> str:
        """Convert image to grayscale grid (0-9)"""
        try:
            # Load and resize to 28×28 grayscale
            img = Image.open(image_path).convert('L')
            img = img.resize(self.target_size, Image.Resampling.LANCZOS)

            # Convert to numpy array
            pixels = np.array(img)

            # Quantize to 0-9 (divide 256 levels into 10 bins)
            quantized = (pixels // 26).astype(np.uint8)
            quantized = np.clip(quantized, 0, 9)

            # Convert to text grid
            grid_lines = []
            for row in quantized:
                grid_lines.append(''.join(str(val) for val in row))

            return '\n'.join(grid_lines)

        except Exception as e:
            print(f"  ✗ Error encoding {image_path}: {e}")
            return None

    def format_for_training(self, grid: str, label: str) -> str:
        """Format as training sample with label"""
        return f"[IMAGE:{label}]\n{grid}\n[/IMAGE]\n"


class AudioEncoder:
    """Encode audio to ARC-style text grids via mel-spectrogram"""

    def __init__(self, n_mels: int = 28, target_length: int = 28):
        self.n_mels = n_mels
        self.target_length = target_length

    def encode_audio(self, audio_path: Path, sr: int = 16000) -> str:
        """Convert audio to mel-spectrogram grid (0-9)"""
        try:
            # Load audio
            y, _ = librosa.load(audio_path, sr=sr, duration=2.0)

            # Generate mel-spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=y, sr=sr, n_mels=self.n_mels,
                hop_length=len(y) // self.target_length
            )

            # Convert to dB and normalize
            mel_db = librosa.power_to_db(mel_spec, ref=np.max)
            mel_db = (mel_db + 80) / 80  # Normalize to [0, 1]

            # Resize to exactly target_length
            if mel_db.shape[1] > self.target_length:
                mel_db = mel_db[:, :self.target_length]
            elif mel_db.shape[1] < self.target_length:
                pad_width = self.target_length - mel_db.shape[1]
                mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode='constant')

            # Quantize to 0-9
            quantized = (mel_db * 9.999).astype(np.uint8)
            quantized = np.clip(quantized, 0, 9)

            # Convert to text grid
            grid_lines = []
            for row in quantized:
                grid_lines.append(''.join(str(val) for val in row))

            return '\n'.join(grid_lines)

        except Exception as e:
            print(f"  ✗ Error encoding {audio_path}: {e}")
            return None

    def format_for_training(self, grid: str, label: str, audio_type: str) -> str:
        """Format as training sample with label and type"""
        return f"[AUDIO_{audio_type}:{label}]\n{grid}\n[/AUDIO_{audio_type}]\n"


class TTSGenerator:
    """Generate TTS audio using espeak (lightweight, no GPU needed)"""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # Check if espeak is installed
        try:
            subprocess.run(['espeak', '--version'], capture_output=True, check=True)
            self.available = True
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("⚠️  espeak not found. Install with: sudo apt-get install espeak")
            self.available = False

    def generate_speech(self, text: str, output_file: Path) -> bool:
        """Generate speech audio file using espeak"""
        if not self.available:
            return False

        try:
            # Generate WAV file
            subprocess.run([
                'espeak',
                '-w', str(output_file),
                '-s', '150',  # Speed (words per minute)
                text
            ], check=True, capture_output=True)

            return output_file.exists()

        except subprocess.CalledProcessError as e:
            print(f"  ✗ TTS generation failed for '{text}': {e}")
            return False


class MultimodalSampleGenerator:
    """Generate rich multimodal training samples"""

    def __init__(self, extracted_dir: Path, output_dir: Path):
        self.extracted_dir = extracted_dir
        self.output_dir = output_dir
        self.output_dir.mkdir(exist_ok=True, parents=True)

        self.image_encoder = ImageEncoder()
        self.audio_encoder = AudioEncoder()
        self.tts = TTSGenerator(output_dir / "tts_audio")

    def create_esc50_samples(self, num_samples: int = 500) -> List[str]:
        """Create Image + Spoken Label + Environmental Sound samples from ESC-50"""
        print("\n🎵 Creating ESC-50 multimodal samples...")

        esc50_dir = DOWNLOADS_DIR / "esc50" / "ESC-50"
        audio_dir = esc50_dir / "audio"
        meta_file = esc50_dir / "meta" / "esc50.csv"

        if not meta_file.exists():
            print(f"  ✗ ESC-50 metadata not found: {meta_file}")
            return []

        # Load metadata
        import csv
        samples = []

        with open(meta_file) as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= num_samples:
                    break

                # Get audio file and category
                audio_file = audio_dir / row['filename']
                category = row['category']

                if not audio_file.exists():
                    continue

                # TODO: Generate matching image (for now, placeholder)
                # In production: use COCO images matching the category
                # For now: create text representation

                # Generate TTS for category name
                tts_file = self.tts.output_dir / f"tts_{category.replace(' ', '_')}.wav"
                if not tts_file.exists():
                    self.tts.generate_speech(category, tts_file)

                # Encode environmental sound
                env_audio_grid = self.audio_encoder.encode_audio(audio_file)
                if env_audio_grid is None:
                    continue

                # Encode TTS if available
                tts_grid = None
                if tts_file.exists():
                    tts_grid = self.audio_encoder.encode_audio(tts_file)

                # Create multimodal sample
                sample_parts = []

                # Add TTS (spoken word)
                if tts_grid:
                    sample_parts.append(
                        self.audio_encoder.format_for_training(tts_grid, category, "WORD")
                    )

                # Add environmental sound
                sample_parts.append(
                    self.audio_encoder.format_for_training(env_audio_grid, category, "SOUND")
                )

                # Combine into one rich sample
                samples.append(''.join(sample_parts))

        print(f"✅ Created {len(samples)} ESC-50 multimodal samples")
        return samples

    def save_samples(self, samples: List[str], filename: str):
        """Save samples to file"""
        output_file = self.output_dir / filename

        with open(output_file, 'w') as f:
            for sample in samples:
                f.write(sample)
                f.write("\n---\n")  # Separator between samples

        print(f"💾 Saved {len(samples)} samples to {output_file}")


def main():
    print("="*80)
    print("🚀 MULTIMODAL DATA PROCESSING PIPELINE")
    print("="*80)

    # Step 1: Extract archives
    extractor = ArchiveExtractor()
    extraction_results = extractor.extract_all()

    # Save extraction results
    results_file = PROCESSED_DIR / "extraction_results.json"
    with open(results_file, 'w') as f:
        json.dump(extraction_results, f, indent=2)

    print(f"\n💾 Extraction results saved to: {results_file}")

    # Step 2: Generate multimodal samples
    generator = MultimodalSampleGenerator(
        extracted_dir=PROCESSED_DIR,
        output_dir=PROCESSED_DIR / "multimodal_samples"
    )

    # Start with ESC-50 (already extracted)
    esc50_samples = generator.create_esc50_samples(num_samples=500)
    generator.save_samples(esc50_samples, "stage1_esc50_samples.txt")

    print("\n" + "="*80)
    print("✅ DATA PROCESSING COMPLETE")
    print("="*80)
    print(f"📁 Processed data: {PROCESSED_DIR}")
    print("\nNext steps:")
    print("1. Process COCO images + captions (requires extraction)")
    print("2. Process LibriSpeech audio + transcripts (requires extraction)")
    print("3. Create 3-stage training splits")
    print("4. Implement developmental dataloader")

    return 0


if __name__ == '__main__':
    sys.exit(main())
