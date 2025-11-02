#!/usr/bin/env python3
"""
Parallel Dataset Downloader for Multimodal Convergence Experiment

Downloads ALL datasets simultaneously to maximize GFibre bandwidth.
Shows real-time progress for all downloads.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List
import requests
from tqdm import tqdm
import urllib.request

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

class ParallelDownloader:
    def __init__(self, manifest_path: str, max_workers: int = 10):
        self.manifest_path = Path(manifest_path)
        self.max_workers = max_workers
        self.download_dir = self.manifest_path.parent / "downloads"
        self.download_dir.mkdir(exist_ok=True)

        with open(self.manifest_path) as f:
            self.manifest = json.load(f)

        self.results = {}

    def download_gutenberg_book(self, book_id: str, output_dir: Path) -> Dict:
        """Download single Gutenberg book"""
        url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
        output_file = output_dir / f"gutenberg_{book_id}.txt"

        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))

            with open(output_file, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True,
                         desc=f"Gutenberg {book_id}", leave=False) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))

            return {
                'status': 'success',
                'file': str(output_file),
                'size': output_file.stat().st_size
            }
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }

    def download_url(self, url: str, output_file: Path, desc: str) -> Dict:
        """Download file from URL with progress bar"""
        try:
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))

            with open(output_file, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True,
                         desc=desc, leave=False) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))

            return {
                'status': 'success',
                'file': str(output_file),
                'size': output_file.stat().st_size
            }
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }

    def download_all_gutenberg(self) -> List[Dict]:
        """Download all Gutenberg books in parallel"""
        print("\n📚 Downloading Project Gutenberg books...")

        output_dir = self.download_dir / "gutenberg"
        output_dir.mkdir(exist_ok=True)

        book_ids = self.manifest['datasets']['text_only']['sources'][0]['book_ids']

        # Extract just the numeric IDs
        book_ids = [bid.split(",")[0].strip('"') for bid in book_ids[::2]]  # Every other is ID

        results = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self.download_gutenberg_book, book_id, output_dir): book_id
                for book_id in book_ids
            }

            for future in tqdm(as_completed(futures), total=len(futures), desc="Gutenberg Progress"):
                result = future.result()
                results.append(result)

        success_count = sum(1 for r in results if r['status'] == 'success')
        print(f"✅ Downloaded {success_count}/{len(results)} Gutenberg books")

        return results

    def download_coco(self) -> Dict:
        """Download COCO dataset"""
        print("\n🖼️  Downloading COCO train2017...")

        output_dir = self.download_dir / "coco"
        output_dir.mkdir(exist_ok=True)

        coco_source = self.manifest['datasets']['image_text']['sources'][0]

        # Download images
        images_url = coco_source['urls']['images']
        images_file = output_dir / "train2017.zip"

        print("Downloading images (18GB, this will take a while)...")
        result_images = self.download_url(images_url, images_file, "COCO Images")

        # Download annotations
        annotations_url = coco_source['urls']['annotations']
        annotations_file = output_dir / "annotations_trainval2017.zip"

        print("Downloading annotations...")
        result_annotations = self.download_url(annotations_url, annotations_file, "COCO Annotations")

        if result_images['status'] == 'success' and result_annotations['status'] == 'success':
            print("✅ COCO dataset downloaded")
            return {'status': 'success', 'images': result_images, 'annotations': result_annotations}
        else:
            print("❌ COCO download failed")
            return {'status': 'error', 'images': result_images, 'annotations': result_annotations}

    def download_librispeech(self) -> Dict:
        """Download LibriSpeech dataset"""
        print("\n🎧 Downloading LibriSpeech train-clean-100...")

        output_dir = self.download_dir / "librispeech"
        output_dir.mkdir(exist_ok=True)

        url = self.manifest['datasets']['audio_text']['sources'][0]['url']
        output_file = output_dir / "train-clean-100.tar.gz"

        print("Downloading (6.3GB)...")
        result = self.download_url(url, output_file, "LibriSpeech")

        if result['status'] == 'success':
            print("✅ LibriSpeech downloaded")
        else:
            print(f"❌ LibriSpeech failed: {result.get('error')}")

        return result

    def download_esc50(self) -> Dict:
        """Download ESC-50 environmental sounds"""
        print("\n🔊 Downloading ESC-50 environmental sounds...")

        output_dir = self.download_dir / "esc50"
        output_dir.mkdir(exist_ok=True)

        # Clone from GitHub
        import subprocess
        try:
            subprocess.run([
                'git', 'clone',
                'https://github.com/karolpiczak/ESC-50.git',
                str(output_dir / 'ESC-50')
            ], check=True)

            print("✅ ESC-50 downloaded")
            return {'status': 'success'}
        except Exception as e:
            print(f"❌ ESC-50 failed: {e}")
            return {'status': 'error', 'error': str(e)}

    def download_all(self):
        """Download everything in parallel"""
        print("="*80)
        print("🚀 PARALLEL DATASET DOWNLOAD")
        print("="*80)
        print(f"Max concurrent downloads: {self.max_workers}")
        print(f"Output directory: {self.download_dir}")
        print()

        start_time = time.time()

        # Launch all downloads in parallel
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(self.download_all_gutenberg): "Gutenberg",
                executor.submit(self.download_coco): "COCO",
                executor.submit(self.download_librispeech): "LibriSpeech",
                executor.submit(self.download_esc50): "ESC-50",
            }

            results = {}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    results[name] = future.result()
                except Exception as e:
                    print(f"❌ {name} failed with exception: {e}")
                    results[name] = {'status': 'error', 'error': str(e)}

        elapsed = time.time() - start_time

        print("\n" + "="*80)
        print("📊 DOWNLOAD SUMMARY")
        print("="*80)

        for name, result in results.items():
            if isinstance(result, list):
                success_count = sum(1 for r in result if r.get('status') == 'success')
                print(f"{name}: {success_count}/{len(result)} succeeded")
            elif result.get('status') == 'success':
                print(f"{name}: ✅ Success")
            else:
                print(f"{name}: ❌ Failed - {result.get('error', 'Unknown error')}")

        print(f"\n⏱️  Total time: {elapsed/60:.1f} minutes")
        print(f"📁 Downloads saved to: {self.download_dir}")

        return results


def main():
    manifest_path = PROJECT_ROOT / "data" / "DOWNLOAD_MANIFEST.json"

    if not manifest_path.exists():
        print(f"❌ Manifest not found: {manifest_path}")
        return 1

    downloader = ParallelDownloader(str(manifest_path), max_workers=10)
    results = downloader.download_all()

    # Save results
    results_file = PROJECT_ROOT / "downloads" / "download_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n💾 Results saved to: {results_file}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
