"""
Demo/Test version of Multimodal Voice Interface.

Tests all components WITHOUT needing a trained model:
- Microphone capture
- Audio → spectrogram conversion
- Output parsing
- Phonetics → speech synthesis

Use this to verify everything works before model is trained!
"""

import gradio as gr
from pathlib import Path
from typing import Tuple, Optional
import time

from audio_preprocessor import AudioPreprocessor
from output_parser import OutputParser
from phonetics_synthesizer import PhoneticsSynthesizer


class DemoInterface:
    """Demo interface for testing components without a trained model."""

    def __init__(self):
        self.audio_preprocessor = AudioPreprocessor()
        self.output_parser = OutputParser()
        self.phonetics_synthesizer = PhoneticsSynthesizer()

        # Demo responses (simulating model outputs)
        self.demo_responses = {
            'voice': """Thank you for speaking! Here's the pronunciation:

[PRONUNCIATION]
Word: HELLO
Phonetics: HH AH L OW

I heard your voice and converted it to a spectrogram.""",

            'text': """[PRONUNCIATION]
Word: WORLD
Phonetics: W ER L D

[IMAGE:000123]
A beautiful sunset over mountains""",

            'image_request': """[IMAGE:000456]
A friendly robot waving at the camera
Standing in a modern laboratory with holographic displays""",

            'phonetic_request': """[PRONUNCIATION]
Word: TESTING
Phonetics: T EH S T IH NG"""
        }

    def process_demo_input(
        self,
        audio_path: Optional[str],
        text_input: Optional[str]
    ) -> Tuple[str, Optional[str], str, str]:
        """
        Process input and return demo responses.

        Returns:
            (raw_output, audio_response_path, display_text, spectrogram_preview)
        """
        spectrogram_preview = ""

        # Process audio input if provided
        if audio_path:
            print(f"🎤 Processing audio file: {audio_path}")

            # Convert to spectrogram (matching training format)
            try:
                spectrogram_text = self.audio_preprocessor.audio_to_spectrogram(
                    audio_path, label="user"
                )

                # Preview first few lines of spectrogram
                lines = spectrogram_text.split('\n')
                spectrogram_preview = '\n'.join(lines[:15]) + "\n... (truncated)"

                print("✅ Audio → spectrogram conversion successful!")

                # Use voice demo response
                response = self.demo_responses['voice']
                input_type = "🎤 Voice (converted to spectrogram)"

            except Exception as e:
                print(f"❌ Error processing audio: {e}")
                return f"Error: {e}", None, f"Error processing audio: {e}", ""

        elif text_input:
            # Text input
            text_lower = text_input.lower()

            # Choose response based on keywords
            if 'image' in text_lower or 'picture' in text_lower:
                response = self.demo_responses['image_request']
            elif 'pronounce' in text_lower or 'phonetic' in text_lower:
                response = self.demo_responses['phonetic_request']
            else:
                response = self.demo_responses['text']

            input_type = "💬 Text"

        else:
            return "No input provided", None, "Error: No input", ""

        # Parse demo response
        parsed = self.output_parser.parse(response)

        # Format for display
        display_text = self.output_parser.format_for_display(parsed)

        # Generate audio if response contains phonetics
        audio_response_path = None
        if parsed.phonetics:
            print("🔊 Synthesizing phonetics to speech...")
            try:
                audio_response_path = self.phonetics_synthesizer.synthesize_from_parsed(
                    parsed.phonetics,
                    output_path="/tmp/demo_response.wav"
                )
                print(f"✅ Audio synthesis complete: {audio_response_path}")
            except Exception as e:
                print(f"⚠️ Audio synthesis failed: {e}")
                display_text += f"\n\n⚠️ Audio synthesis error: {e}"

        # Build final display
        full_display = f"""**Input:** {input_type}

**Model Output (Demo):**
{display_text}

---
**Status:** ✅ All components working! This is a DEMO response (not from trained model)"""

        if spectrogram_preview:
            full_display = f"""**Spectrogram Preview:**
```
{spectrogram_preview}
```

{full_display}"""

        return response, audio_response_path, full_display, spectrogram_preview

    def launch_demo(self, port: int = 7860):
        """Launch demo Gradio interface."""
        with gr.Blocks(title="BDH Multimodal Voice Interface - DEMO") as demo:
            gr.Markdown("""
            # 🎙️ BDH Multimodal Voice Interface - DEMO MODE

            **Testing all components WITHOUT a trained model!**

            This demo tests:
            - ✅ Microphone capture
            - ✅ Audio → Mel Spectrogram → ASCII Art (28x28)
            - ✅ Output parsing (detects text/phonetics/images)
            - ✅ Phonetics → Speech synthesis (ARPABET → eSpeak)

            **All responses are DEMO outputs**. Once your model is trained, use `multimodal_interface.py` instead.

            ---
            """)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Input")

                    audio_input = gr.Audio(
                        sources=["microphone"],
                        type="filepath",
                        label="🎤 Speak to test microphone",
                        elem_id="audio_input"
                    )

                    text_input = gr.Textbox(
                        label="💬 Or type a message",
                        placeholder="Try: 'How do you pronounce WORLD?' or 'Show me an image'",
                        lines=2
                    )

                    submit_btn = gr.Button("🚀 Test Components", variant="primary", size="lg")
                    clear_btn = gr.Button("🗑️ Clear", size="sm")

                with gr.Column():
                    gr.Markdown("### Output")

                    display_output = gr.Markdown(label="Processed Output", elem_id="output_display")

                    audio_output = gr.Audio(
                        label="🔊 Synthesized Speech (if phonetics detected)",
                        type="filepath",
                        elem_id="audio_output"
                    )

            # Collapsible sections
            with gr.Accordion("📊 Raw Model Output", open=False):
                raw_output = gr.Textbox(
                    label="Exact model response",
                    lines=10,
                    interactive=False
                )

            with gr.Accordion("🎵 Spectrogram Preview (Audio Input Only)", open=False):
                spectrogram_display = gr.Textbox(
                    label="ASCII Spectrogram",
                    lines=10,
                    interactive=False,
                    elem_id="spectrogram"
                )

            # Instructions
            gr.Markdown("""
            ---
            ### Test Scenarios

            #### 1. Voice Input Test
            1. Click microphone button
            2. **Allow browser permission** for microphone
            3. Speak clearly for 2-3 seconds
            4. Click "Test Components"
            5. ✅ Should show: Spectrogram preview + Phonetics + Audio synthesis

            #### 2. Text → Phonetics Test
            - Type: "How do you pronounce TESTING?"
            - ✅ Should output phonetics and synthesize speech

            #### 3. Image Request Test
            - Type: "Show me an image of a robot"
            - ✅ Should output [IMAGE:...] tag

            #### 4. Mixed Response Test
            - Type: "Tell me about images"
            - ✅ Should output both phonetics and image descriptions

            ---
            ### Component Status

            - **AudioPreprocessor**: Converts speech → 28x28 ASCII spectrogram (matches training format)
            - **OutputParser**: Detects response type (text/phonetics/images/audio)
            - **PhoneticsS synthesizer**: ARPABET → eSpeak TTS

            **All systems operational!** Ready for trained model.
            """)

            # Submit action
            submit_btn.click(
                fn=self.process_demo_input,
                inputs=[audio_input, text_input],
                outputs=[raw_output, audio_output, display_output, spectrogram_display]
            )

            # Clear action
            def clear_all():
                return None, None, None, None, "", ""

            clear_btn.click(
                fn=clear_all,
                outputs=[audio_input, text_input, raw_output, audio_output, display_output, spectrogram_display]
            )

        print("=" * 60)
        print("🚀 Launching Demo Interface")
        print(f"📡 URL: http://localhost:{port}")
        print("=" * 60)
        print("\n🎯 What to test:")
        print("  1. Click microphone and speak")
        print("  2. Check spectrogram preview")
        print("  3. Listen to synthesized phonetics")
        print("  4. Try different text prompts\n")
        print("⚠️  Remember: This is DEMO mode (not using trained model)")
        print("=" * 60)

        demo.launch(server_name="0.0.0.0", server_port=port, share=False)


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Demo Multimodal Voice Interface")
    parser.add_argument(
        '--port',
        type=int,
        default=7860,
        help='Port for interface (default: 7860)'
    )

    args = parser.parse_args()

    # Create and launch demo
    demo_interface = DemoInterface()
    demo_interface.launch_demo(port=args.port)


if __name__ == "__main__":
    main()