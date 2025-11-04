"""
Multimodal Voice Interface for BDH Model.

TRUE multimodal testing: Tests the model's learned cross-modal capabilities.
- Audio input: Your speech → spectrogram → model
- Audio output: Model → phonetics → synthesized speech
- Image handling: Model can output/describe images
- Text: Standard conversation

This tests what the model ACTUALLY learned, not external wrappers!
"""

import gradio as gr
import torch
import sys
from pathlib import Path
import tempfile
from typing import Tuple, Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from interfaces.multimodal_voice.audio_preprocessor import AudioPreprocessor
from interfaces.multimodal_voice.output_parser import OutputParser, ParsedOutput
from interfaces.multimodal_voice.phonetics_synthesizer import PhoneticsSynthesizer
from src.models.bdh_instrumented import InstrumentedBDH


class MultimodalVoiceInterface:
    """Main interface for voice interaction with BDH model."""

    def __init__(self, checkpoint_path: str, device: str = 'cuda:0'):
        """
        Initialize interface.

        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to run model on
        """
        self.device = device
        self.checkpoint_path = checkpoint_path

        # Initialize components
        self.audio_preprocessor = AudioPreprocessor()
        self.output_parser = OutputParser()
        self.phonetics_synthesizer = PhoneticsSynthesizer()

        # Load model
        print(f"Loading model from {checkpoint_path}...")
        self.model = self._load_model(checkpoint_path)
        self.model.eval()
        print("Model loaded successfully!")

        # Tokenizer (simple char-level for now)
        self.char_to_idx, self.idx_to_char = self._build_vocab()

    def _load_model(self, checkpoint_path: str) -> InstrumentedBDH:
        """Load trained model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Extract config (adjust based on your checkpoint structure)
        config = checkpoint.get('config', {
            'd_model': 768,
            'num_layers': 12,
            'vocab_size': 256,  # Will be adjusted based on vocab
            'block_size': 256,
        })

        # Create model
        model = InstrumentedBDH(
            d_model=config['d_model'],
            num_layers=config['num_layers'],
            vocab_size=config['vocab_size'],
            block_size=config['block_size']
        ).to(self.device)

        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])

        return model

    def _build_vocab(self) -> Tuple[dict, dict]:
        """Build character vocabulary (simple tokenizer)."""
        # Extended ASCII + special tokens
        chars = list(range(256))
        char_to_idx = {chr(c): c for c in chars}
        idx_to_char = {c: chr(c) for c in chars}
        return char_to_idx, idx_to_char

    def encode(self, text: str) -> torch.Tensor:
        """Encode text to token indices."""
        tokens = [self.char_to_idx.get(c, 0) for c in text]
        return torch.tensor(tokens, dtype=torch.long, device=self.device)

    def decode(self, tokens: torch.Tensor) -> str:
        """Decode token indices to text."""
        if tokens.dim() > 1:
            tokens = tokens.squeeze()
        chars = [self.idx_to_char.get(int(t), '?') for t in tokens.cpu().numpy()]
        return ''.join(chars)

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        """Generate response from text prompt."""
        self.model.eval()

        with torch.no_grad():
            # Encode prompt
            tokens = self.encode(prompt).unsqueeze(0)  # Add batch dimension

            # Generate
            for _ in range(max_new_tokens):
                # Crop to block size
                tokens_crop = tokens[:, -self.model.config.block_size:]

                # Forward pass
                logits, _ = self.model(tokens_crop)

                # Get next token (greedy decoding)
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)

                # Append
                tokens = torch.cat([tokens, next_token], dim=1)

                # Stop at end marker (newline or special token)
                if self.decode(next_token).strip() == '\n\n':
                    break

            # Decode all tokens
            full_text = self.decode(tokens[0])

            # Extract only the generated part (after prompt)
            generated = full_text[len(prompt):]

            return generated

    def process_voice_input(
        self,
        audio_path: str,
        text_input: Optional[str] = None
    ) -> Tuple[str, Optional[str], str]:
        """
        Process voice or text input and generate multimodal response.

        Args:
            audio_path: Path to audio file (from microphone)
            text_input: Optional text input (if no audio)

        Returns:
            (text_response, audio_response_path, display_text)
        """
        # Prepare input for model
        if audio_path:
            # Convert audio to spectrogram format (matching training)
            spectrogram_text = self.audio_preprocessor.audio_to_spectrogram(
                audio_path, label="user"
            )
            prompt = spectrogram_text
            input_type = "🎤 Voice (spectrogram)"
        elif text_input:
            prompt = text_input
            input_type = "💬 Text"
        else:
            return "No input provided", None, "Error: No input"

        # Generate response from model
        print(f"Generating response from {input_type}...")
        response = self.generate(prompt)

        # Parse model output
        parsed = self.output_parser.parse(response)

        # Format for display
        display_text = self.output_parser.format_for_display(parsed)

        # Generate audio if model output phonetics
        audio_response_path = None
        if parsed.phonetics:
            print("Model generated phonetics, synthesizing audio...")
            audio_response_path = self.phonetics_synthesizer.synthesize_from_parsed(
                parsed.phonetics,
                output_path="/tmp/model_response.wav"
            )

        return response, audio_response_path, f"**Input:** {input_type}\n\n**Model Output:**\n{display_text}"

    def launch_interface(self, share: bool = False, port: int = 7860):
        """Launch Gradio interface."""
        with gr.Blocks(title="BDH Multimodal Voice Interface") as demo:
            gr.Markdown("""
            # 🎙️ BDH Multimodal Voice Interface

            **TRUE multimodal testing** - Tests what the model ACTUALLY learned!

            - 🎤 **Voice Input**: Speak → model processes spectrograms
            - 🔊 **Voice Output**: Model generates phonetics → you hear it
            - 🖼️ **Images**: Model can describe images
            - 💬 **Text**: Standard conversation

            This tests the model's cross-modal learning, not external tools!
            """)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Input")
                    audio_input = gr.Audio(
                        source="microphone",
                        type="filepath",
                        label="🎤 Speak to the model"
                    )
                    text_input = gr.Textbox(
                        label="💬 Or type a message",
                        placeholder="Type here if not using voice..."
                    )
                    submit_btn = gr.Button("Send", variant="primary")

                with gr.Column():
                    gr.Markdown("### Output")
                    display_output = gr.Markdown(label="Model Response")
                    raw_output = gr.Textbox(
                        label="Raw Model Output",
                        lines=10,
                        interactive=False
                    )
                    audio_output = gr.Audio(
                        label="🔊 Model Voice (if phonetics generated)",
                        type="filepath"
                    )

            # Clear button
            clear_btn = gr.Button("Clear")

            # Submit action
            submit_btn.click(
                fn=self.process_voice_input,
                inputs=[audio_input, text_input],
                outputs=[raw_output, audio_output, display_output]
            )

            # Clear action
            clear_btn.click(
                fn=lambda: (None, None, None, None, ""),
                outputs=[audio_input, text_input, raw_output, audio_output, display_output]
            )

            gr.Markdown("""
            ---
            ### How It Works

            1. **Voice Input**: Your speech → mel spectrogram → ASCII art (same as training)
            2. **Model Processing**: BDH model processes the spectrogram
            3. **Output Parsing**: Detects if response is text, phonetics, image description, or audio
            4. **Voice Output**: If phonetics detected → ARPABET → synthesized speech

            This tests the model's ACTUAL learned capabilities, not external wrappers!
            """)

        demo.launch(share=share, server_port=port)


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Multimodal Voice Interface for BDH Model")
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda:0',
        help='Device to run on (default: cuda:0)'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=7860,
        help='Port for Gradio interface (default: 7860)'
    )
    parser.add_argument(
        '--share',
        action='store_true',
        help='Create public shareable link'
    )

    args = parser.parse_args()

    # Create and launch interface
    interface = MultimodalVoiceInterface(
        checkpoint_path=args.checkpoint,
        device=args.device
    )

    interface.launch_interface(share=args.share, port=args.port)


if __name__ == "__main__":
    main()
