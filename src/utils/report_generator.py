#!/usr/bin/env python3
"""
PDF Report Generator for BDH Experiments

Creates comprehensive status reports for running or completed experiments including:
- Experiment details from README
- Dataset composition and sources
- Current training metrics with graphs
- Checkpoint inventory

Usage:
    python -m src.utils.report_generator --run experiments/BDH_v12_Unified_Dataset/runs/20251118_162424
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT


class ExperimentReportGenerator:
    """Generate comprehensive PDF reports for BDH experiments."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.experiment_dir = run_dir.parent.parent
        self.config_path = run_dir / "config.json"
        self.metrics_path = run_dir / "metrics.jsonl"
        self.readme_path = self.experiment_dir / "README.md"
        self.checkpoints_dir = run_dir / "checkpoints"

        # Load data
        self.config = self._load_config()
        self.metrics = self._load_metrics()

        # Output path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_path = run_dir / f"status_report_{timestamp}.pdf"

        # Styles
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()

    def _setup_custom_styles(self):
        """Create custom paragraph styles."""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1f77b4'),
            spaceAfter=30,
            alignment=TA_CENTER
        ))

        # Section header
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2ca02c'),
            spaceAfter=12,
            spaceBefore=20
        ))

        # Subsection header
        self.styles.add(ParagraphStyle(
            name='SubsectionHeader',
            parent=self.styles['Heading3'],
            fontSize=12,
            textColor=colors.HexColor('#ff7f0e'),
            spaceAfter=6,
            spaceBefore=12
        ))

    def _load_config(self) -> dict[str, Any]:
        """Load experiment configuration."""
        with open(self.config_path) as f:
            config = json.load(f)

        # Derive run_timestamp from directory name if not present
        if 'run_timestamp' not in config:
            config['run_timestamp'] = self.run_dir.name

        # Map alternative key names
        if 'max_grad_norm' not in config and 'grad_clip' in config:
            config['max_grad_norm'] = config['grad_clip']

        # Provide defaults for optional fields
        config.setdefault('min_iterations', 0)
        config.setdefault('max_grad_norm', 1.0)

        return config

    def _load_metrics(self) -> list[dict[str, Any]]:
        """Load all training metrics."""
        metrics = []
        with open(self.metrics_path) as f:
            for line in f:
                metrics.append(json.loads(line))
        return metrics

    def _read_readme(self) -> str:
        """Read experiment README."""
        if self.readme_path.exists():
            return self.readme_path.read_text()
        return "README.md not found"

    def generate(self) -> Path:
        """Generate complete PDF report."""
        doc = SimpleDocTemplate(
            str(self.output_path),
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18
        )

        # Build content
        story = []

        # Title page
        story.extend(self._create_title_page())
        story.append(PageBreak())

        # Experiment details
        story.extend(self._create_experiment_details())
        story.append(PageBreak())

        # Initial Findings (if available in README)
        findings_section = self._create_initial_findings_section()
        if findings_section:
            story.extend(findings_section)
            story.append(PageBreak())

        # Dataset composition
        story.extend(self._create_dataset_section())
        story.append(PageBreak())

        # Training metrics and graphs
        story.extend(self._create_metrics_section())
        story.append(PageBreak())

        # Checkpoint inventory
        story.extend(self._create_checkpoint_section())

        # Build PDF
        doc.build(story)

        return self.output_path

    def _create_title_page(self) -> list:
        """Create title page."""
        story = []

        # Title
        title = Paragraph(
            f"BDH Experiment Status Report<br/>{self.config['experiment']}",
            self.styles['CustomTitle']
        )
        story.append(title)
        story.append(Spacer(1, 0.5 * inch))

        # Calculate elapsed time from timestamps if available
        latest = self.metrics[-1]
        first = self.metrics[0]
        if 'elapsed_seconds' in latest:
            elapsed_str = self._format_duration(latest['elapsed_seconds'])
        elif 'timestamp' in latest and 'timestamp' in first:
            elapsed_seconds = latest['timestamp'] - first['timestamp']
            elapsed_str = self._format_duration(elapsed_seconds)
        else:
            elapsed_str = "N/A"

        # Run info
        run_info = [
            f"<b>Run:</b> {self.config['run_timestamp']}",
            f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"<b>Version:</b> {self.config.get('version', 'N/A')}",
            "",
            f"<b>Current Iteration:</b> {latest['iteration']:,}",
            f"<b>Total Iterations:</b> {len(self.metrics):,} logged",
            f"<b>Elapsed Time:</b> {elapsed_str}",
        ]

        for line in run_info:
            story.append(Paragraph(line, self.styles['Normal']))
            story.append(Spacer(1, 6))

        story.append(Spacer(1, 0.5 * inch))

        # Hypothesis
        story.append(Paragraph("<b>Hypothesis:</b>", self.styles['Heading3']))
        story.append(Paragraph(self.config.get('hypothesis', 'N/A'), self.styles['Normal']))

        return story

    def _create_experiment_details(self) -> list:
        """Create experiment details section from README."""
        story = []

        story.append(Paragraph("Experiment Overview", self.styles['SectionHeader']))
        story.append(Spacer(1, 6))

        # Parse README sections
        readme = self._read_readme()
        sections = self._parse_readme_sections(readme)

        # Research Question - Clean, concise format
        if 'Research Question' in sections:
            story.append(Paragraph("Research Question", self.styles['SubsectionHeader']))
            # Extract just the key question, skip long explanations
            question_text = self._extract_first_paragraph(sections['Research Question'])
            story.append(Paragraph(question_text, self.styles['Normal']))
            story.append(Spacer(1, 16))

        # Model Architecture - Clean table
        story.append(Paragraph("Model Architecture", self.styles['SubsectionHeader']))
        story.append(Spacer(1, 6))

        arch_data = [
            ['Parameter', 'Value'],
            ['Embedding Dimension', str(self.config['model']['n_embd'])],
            ['Layers (Iterations)', str(self.config['model']['n_layer'])],
            ['Attention Heads', str(self.config['model']['n_head'])],
            ['Vocabulary Size', str(self.config['model']['vocab_size'])],
            ['Dropout', str(self.config['model']['dropout'])],
            ['Total Parameters', f"~{self._estimate_params():,}"],
        ]

        arch_table = Table(arch_data, colWidths=[3.2*inch, 2.3*inch])
        arch_table.setStyle(TableStyle([
            # Header styling
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('TOPPADDING', (0, 0), (-1, 0), 8),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            # Data rows
            ('ALIGN', (0, 1), (0, -1), 'LEFT'),
            ('ALIGN', (1, 1), (1, -1), 'RIGHT'),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('TOPPADDING', (0, 1), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
            ('RIGHTPADDING', (0, 0), (-1, -1), 10),
            # Alternating row colors
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
            # Grid
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor('#2c3e50')),
        ]))
        story.append(arch_table)
        story.append(Spacer(1, 20))

        # Training Hyperparameters - Clean table
        story.append(Paragraph("Training Hyperparameters", self.styles['SubsectionHeader']))
        story.append(Spacer(1, 6))

        hyper_data = [
            ['Parameter', 'Value'],
            ['Learning Rate', f"{self.config.get('learning_rate', 0):.0e}"],
            ['LR Schedule', self.config.get('lr_schedule', 'N/A')],
            ['Batch Size', str(self.config.get('batch_size', 'N/A'))],
            ['Block Size', f"{self.config.get('block_size', 0):,} tokens"],
            ['Gradient Accumulation', str(self.config.get('gradient_accumulation_steps', 1))],
            ['Max Gradient Norm', str(self.config.get('max_grad_norm', 1.0))],
            ['Max Iterations', f"{self.config.get('max_iters', 0):,}"],
        ]

        # Add warmup info if using warmup schedule
        if self.config.get('lr_schedule') == 'warmup_cosine':
            hyper_data.append(['Warmup Iterations', f"{self.config.get('warmup_iters', 0):,}"])
            hyper_data.append(['Min LR Ratio', f"{self.config.get('min_lr_ratio', 0.1)}"])

        hyper_table = Table(hyper_data, colWidths=[3.2*inch, 2.3*inch])
        hyper_table.setStyle(TableStyle([
            # Header styling
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('TOPPADDING', (0, 0), (-1, 0), 8),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            # Data rows
            ('ALIGN', (0, 1), (0, -1), 'LEFT'),
            ('ALIGN', (1, 1), (1, -1), 'RIGHT'),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('TOPPADDING', (0, 1), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
            ('RIGHTPADDING', (0, 0), (-1, -1), 10),
            # Alternating row colors
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
            # Grid
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor('#2c3e50')),
        ]))
        story.append(hyper_table)
        story.append(Spacer(1, 20))

        # Convergence Criteria - if available (keep together on same page)
        if 'convergence' in self.config:
            conv = self.config['convergence']
            conv_data = [
                ['Criterion', 'Target'],
                ['Loss Variance', f"< {conv.get('threshold', 'N/A')}"],
                ['Max Sparsity', f"≤ {conv.get('max_sparsity', 0) * 100:.1f}%"],
                ['Min Accuracy', f"≥ {conv.get('min_accuracy', 0) * 100:.1f}%"],
                ['Max Gradient Norm', f"< {conv.get('max_gradient_norm', 'N/A')}"],
                ['Stability Window', f"{conv.get('stability_check', 'N/A')} checks"],
            ]

            conv_table = Table(conv_data, colWidths=[3.2*inch, 2.3*inch])
            conv_table.setStyle(TableStyle([
                # Header styling
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('TOPPADDING', (0, 0), (-1, 0), 8),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                # Data rows
                ('ALIGN', (0, 1), (0, -1), 'LEFT'),
                ('ALIGN', (1, 1), (1, -1), 'RIGHT'),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 1), (-1, -1), 10),
                ('TOPPADDING', (0, 1), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
                ('LEFTPADDING', (0, 0), (-1, -1), 10),
                ('RIGHTPADDING', (0, 0), (-1, -1), 10),
                # Alternating row colors
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
                # Grid
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor('#2c3e50')),
            ]))

            # Keep header and table together on same page
            story.append(KeepTogether([
                Paragraph("Convergence Criteria", self.styles['SubsectionHeader']),
                Spacer(1, 6),
                conv_table
            ]))

        return story

    def _create_initial_findings_section(self) -> list | None:
        """Create Initial Findings section from README if available."""
        readme = self._read_readme()
        sections = self._parse_readme_sections(readme)

        # Look for "Initial Findings" section in README
        findings_key = None
        for key in sections.keys():
            if 'initial findings' in key.lower():
                findings_key = key
                break

        if not findings_key:
            return None  # No findings section found

        story = []
        story.append(Paragraph("Initial Findings", self.styles['SectionHeader']))
        story.append(Spacer(1, 12))

        # Parse findings content
        findings_text = sections[findings_key]

        # Split into paragraphs and subsections
        paragraphs = findings_text.split('\n\n')

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Check if it's a subsection header (starts with ###)
            if para.startswith('###'):
                header_text = para.replace('###', '').strip()
                story.append(Paragraph(header_text, self.styles['SubsectionHeader']))
                story.append(Spacer(1, 6))
            # Check for bold emphasis (** or ✅/❌)
            elif para.startswith('**') or '✅' in para or '❌' in para:
                # Clean markdown and preserve formatting hints
                cleaned = self._markdown_to_text(para)
                story.append(Paragraph(f"<b>{cleaned}</b>", self.styles['Normal']))
                story.append(Spacer(1, 8))
            # Check for code blocks
            elif para.startswith('```'):
                # Extract code content
                code_content = para.replace('```', '').strip()
                # Use a code-like style
                code_style = ParagraphStyle(
                    'Code',
                    parent=self.styles['Normal'],
                    fontName='Courier',
                    fontSize=9,
                    leftIndent=20,
                    textColor=colors.HexColor('#333333'),
                    backColor=colors.HexColor('#f5f5f5')
                )
                story.append(Paragraph(code_content.replace('\n', '<br/>'), code_style))
                story.append(Spacer(1, 8))
            # Check for bullet points
            elif para.startswith('- ') or para.startswith('* '):
                # Extract bullets
                bullets = [line.strip() for line in para.split('\n') if line.strip().startswith(('- ', '* '))]
                for bullet in bullets:
                    bullet_text = bullet[2:].strip()  # Remove "- " or "* "
                    cleaned = self._markdown_to_text(bullet_text)
                    story.append(Paragraph(f"• {cleaned}", self.styles['Normal']))
                    story.append(Spacer(1, 4))
                story.append(Spacer(1, 8))
            else:
                # Regular paragraph
                cleaned = self._markdown_to_text(para)
                story.append(Paragraph(cleaned, self.styles['Normal']))
                story.append(Spacer(1, 8))

        return story

    def _create_dataset_section(self) -> list:
        """Create dataset composition section."""
        story = []

        story.append(Paragraph("Dataset Composition", self.styles['SectionHeader']))

        # Dataset overview
        dataset = self.config.get('dataset', {})

        # If no dataset section, show basic config info instead
        if not dataset:
            story.append(Paragraph("Dataset information not available in config.", self.styles['Normal']))
            story.append(Spacer(1, 12))

            # Show relevant config info
            if 'batch_size' in self.config:
                story.append(Paragraph(f"<b>Batch Size:</b> {self.config['batch_size']}", self.styles['Normal']))
            if 'block_size' in self.config:
                story.append(Paragraph(f"<b>Block Size:</b> {self.config['block_size']:,} tokens", self.styles['Normal']))
            if 'gradient_accumulation_steps' in self.config:
                effective_batch = self.config['batch_size'] * self.config['gradient_accumulation_steps']
                story.append(Paragraph(f"<b>Effective Batch Size:</b> {effective_batch}", self.styles['Normal']))
            if 'tokenizer_path' in self.config:
                story.append(Paragraph(f"<b>Tokenizer:</b> {self.config['tokenizer_path']}", self.styles['Normal']))

            return story

        story.append(Paragraph(f"<b>Total Tokens:</b> {dataset.get('total_tokens', 0):,}", self.styles['Normal']))
        story.append(Paragraph(f"<b>Total Entries:</b> {dataset.get('total_entries', 0):,}", self.styles['Normal']))
        story.append(Spacer(1, 12))

        # Category breakdown
        story.append(Paragraph("Category Distribution", self.styles['SubsectionHeader']))
        story.append(Spacer(1, 6))

        categories = dataset.get('categories', {})
        if categories:
            cat_data = [['Category', 'Entries', 'Tokens', 'Percentage']]

            for cat_name, cat_info in categories.items():
                cat_data.append([
                    cat_name.title(),
                    f"{cat_info['entries']:,}",
                    f"{cat_info['tokens']:,}",
                    f"{cat_info['percent']:.2f}%"
                ])

            cat_table = Table(cat_data, colWidths=[1.5*inch, 1.3*inch, 1.5*inch, 1.2*inch])
            cat_table.setStyle(TableStyle([
                # Header styling
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('TOPPADDING', (0, 0), (-1, 0), 8),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                # Data rows
                ('ALIGN', (0, 1), (0, -1), 'LEFT'),
                ('ALIGN', (1, 1), (-1, -1), 'RIGHT'),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 1), (-1, -1), 10),
                ('TOPPADDING', (0, 1), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
                ('LEFTPADDING', (0, 0), (-1, -1), 10),
                ('RIGHTPADDING', (0, 0), (-1, -1), 10),
                # Alternating row colors
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
                # Grid
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor('#2c3e50')),
            ]))
            story.append(cat_table)

            # Create pie chart
            story.append(Spacer(1, 20))
            pie_chart_path = self._create_dataset_pie_chart(categories)
            if pie_chart_path:
                img = Image(str(pie_chart_path), width=5*inch, height=3.5*inch)
                story.append(img)

        return story

    def _get_metric(self, m: dict, *keys, default=0.0):
        """Get metric value, trying multiple key names."""
        for key in keys:
            if key in m:
                return m[key]
        return default

    def _create_metrics_section(self) -> list:
        """Create training metrics section with graphs."""
        story = []

        story.append(Paragraph("Training Metrics", self.styles['SectionHeader']))

        # Current status
        latest = self.metrics[-1]
        story.append(Paragraph("Current Status", self.styles['SubsectionHeader']))
        story.append(Spacer(1, 6))

        # Get values with fallbacks for different field names
        loss = self._get_metric(latest, 'loss', 'train_loss')
        accuracy = self._get_metric(latest, 'accuracy', default=None)
        sparsity = self._get_metric(latest, 'sparsity', 'hebbian_x_sparsity')
        gradient_norm = self._get_metric(latest, 'gradient_norm', 'grad_norm')

        status_data = [
            ['Metric', 'Value', 'Target', 'Status'],
            ['Iteration', f"{latest['iteration']:,}", f"{self.config['min_iterations']:,} min",
             self._status_icon(latest['iteration'] >= self.config['min_iterations'])],
            ['Loss', f"{loss:.4f}", "Decreasing", "⏳"],
        ]

        # Only include accuracy if present
        if accuracy is not None:
            status_data.append(['Accuracy', f"{accuracy*100:.2f}%", "≥80%",
                                self._status_icon(accuracy >= 0.8)])

        # Include sparsity and gradient norm
        status_data.append(['Sparsity', f"{sparsity*100:.2f}%", "≤50%",
                           self._status_icon(sparsity <= 0.5)])
        status_data.append(['Gradient Norm', f"{gradient_norm:.3f}", "≤1.0",
                           self._status_icon(gradient_norm <= 1.0)])

        status_table = Table(status_data, colWidths=[1.8*inch, 1.4*inch, 1.4*inch, 0.9*inch])
        status_table.setStyle(TableStyle([
            # Header styling
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('TOPPADDING', (0, 0), (-1, 0), 8),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            # Data rows
            ('ALIGN', (0, 1), (0, -1), 'LEFT'),
            ('ALIGN', (1, 1), (2, -1), 'RIGHT'),
            ('ALIGN', (3, 1), (3, -1), 'CENTER'),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('TOPPADDING', (0, 1), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
            ('RIGHTPADDING', (0, 0), (-1, -1), 10),
            # Alternating row colors
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
            # Grid
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor('#2c3e50')),
        ]))
        story.append(status_table)

        # Generate plots - keep title and chart together, use full page width
        plots_path = self._create_training_plots()
        if plots_path:
            # PageBreak ensures charts start on fresh page
            story.append(PageBreak())
            # Keep title and chart together
            story.append(KeepTogether([
                Paragraph("Training Curves", self.styles['SubsectionHeader']),
                Spacer(1, 12),
                Image(str(plots_path), width=7*inch, height=9*inch)
            ]))

        return story

    def _create_checkpoint_section(self) -> list:
        """Create checkpoint inventory section."""
        story = []

        story.append(Paragraph("Checkpoint Inventory", self.styles['SectionHeader']))

        if not self.checkpoints_dir.exists():
            story.append(Paragraph("No checkpoints directory found.", self.styles['Normal']))
            return story

        # List all checkpoints
        checkpoints = sorted(self.checkpoints_dir.glob("checkpoint_*.pt"))

        if not checkpoints:
            story.append(Paragraph("No checkpoints created yet.", self.styles['Normal']))
            return story

        story.append(Paragraph(f"<b>Total Checkpoints:</b> {len(checkpoints)}", self.styles['Normal']))
        story.append(Spacer(1, 12))

        # Table of checkpoints
        ckpt_data = [['Filename', 'Size (MB)', 'Modified']]

        for ckpt in checkpoints:
            stat = ckpt.stat()
            size_mb = stat.st_size / (1024 * 1024)
            modified = datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M')

            ckpt_data.append([
                ckpt.name,
                f"{size_mb:.1f}",
                modified
            ])

        ckpt_table = Table(ckpt_data, colWidths=[3*inch, 1.2*inch, 1.8*inch])
        ckpt_table.setStyle(TableStyle([
            # Header styling
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('TOPPADDING', (0, 0), (-1, 0), 8),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            # Data rows
            ('ALIGN', (0, 1), (0, -1), 'LEFT'),
            ('ALIGN', (1, 1), (2, -1), 'RIGHT'),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('TOPPADDING', (0, 1), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
            ('RIGHTPADDING', (0, 0), (-1, -1), 10),
            # Alternating row colors
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8f9fa')]),
            # Grid
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor('#2c3e50')),
        ]))
        story.append(ckpt_table)

        return story

    def _create_dataset_pie_chart(self, categories: dict) -> Path | None:
        """Create pie chart of dataset categories."""
        try:
            fig, ax = plt.subplots(figsize=(8, 6))

            labels = [cat.title() for cat in categories.keys()]
            sizes = [cat_info['percent'] for cat_info in categories.values()]

            # Sort by size
            sorted_data = sorted(zip(labels, sizes), key=lambda x: x[1], reverse=True)
            labels, sizes = zip(*sorted_data)

            colors_list = plt.cm.Set3(range(len(labels)))

            wedges, texts, autotexts = ax.pie(
                sizes,
                labels=labels,
                autopct='%1.1f%%',
                startangle=90,
                colors=colors_list
            )

            # Make percentage text readable
            for autotext in autotexts:
                autotext.set_color('black')
                autotext.set_fontsize(10)
                autotext.set_weight('bold')

            ax.set_title('Dataset Category Distribution', fontsize=14, weight='bold')

            output_path = self.run_dir / "dataset_pie_chart.png"
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()

            return output_path
        except Exception as e:
            print(f"Warning: Could not create pie chart: {e}", file=sys.stderr)
            return None

    def _create_training_plots(self) -> Path | None:
        """Create training metrics plots - full width for better x-axis visibility."""
        try:
            # Determine which plots to show based on available data
            has_accuracy = any('accuracy' in m for m in self.metrics)
            has_lr = any('lr' in m for m in self.metrics)

            # Decide number of plots
            num_plots = 4  # Loss, Sparsity, Gradient, LR/GPU
            if has_accuracy:
                num_plots += 1

            fig, axes = plt.subplots(num_plots, 1, figsize=(14, 5 * num_plots))
            if num_plots == 1:
                axes = [axes]  # Make iterable
            fig.suptitle('Training Progress', fontsize=20, weight='bold', y=0.995)

            ax_idx = 0

            # Extract data with fallbacks
            iterations = [m['iteration'] for m in self.metrics]
            losses = [self._get_metric(m, 'loss', 'train_loss') for m in self.metrics]
            gradients = [self._get_metric(m, 'gradient_norm', 'grad_norm') for m in self.metrics]

            # Hebbian/sparsity metrics
            x_sparsity = [self._get_metric(m, 'hebbian_x_sparsity', 'sparsity', default=0) * 100 for m in self.metrics]
            y_sparsity = [self._get_metric(m, 'hebbian_y_sparsity', default=0) * 100 for m in self.metrics]

            # Loss
            axes[ax_idx].plot(iterations, losses, 'b-', linewidth=2)
            axes[ax_idx].set_title('Loss over Iterations', fontsize=14, weight='bold')
            axes[ax_idx].set_xlabel('Iteration', fontsize=11)
            axes[ax_idx].set_ylabel('Loss', fontsize=11)
            axes[ax_idx].grid(True, alpha=0.3, linestyle='--')
            axes[ax_idx].tick_params(labelsize=10)
            ax_idx += 1

            # Accuracy (only if present)
            if has_accuracy:
                accuracies = [self._get_metric(m, 'accuracy', default=0) * 100 for m in self.metrics]
                axes[ax_idx].plot(iterations, accuracies, 'g-', linewidth=2)
                axes[ax_idx].axhline(y=80, color='r', linestyle='--', linewidth=2, label='Target: 80%')
                axes[ax_idx].set_title('Accuracy over Iterations', fontsize=14, weight='bold')
                axes[ax_idx].set_xlabel('Iteration', fontsize=11)
                axes[ax_idx].set_ylabel('Accuracy (%)', fontsize=11)
                axes[ax_idx].legend(fontsize=10)
                axes[ax_idx].grid(True, alpha=0.3, linestyle='--')
                axes[ax_idx].tick_params(labelsize=10)
                ax_idx += 1

            # Hebbian Sparsity
            axes[ax_idx].plot(iterations, x_sparsity, 'orange', linewidth=2, label='X (encoder)')
            axes[ax_idx].plot(iterations, y_sparsity, 'purple', linewidth=2, label='Y (decoder)')
            axes[ax_idx].set_title('Hebbian Sparsity over Iterations', fontsize=14, weight='bold')
            axes[ax_idx].set_xlabel('Iteration', fontsize=11)
            axes[ax_idx].set_ylabel('Sparsity (%)', fontsize=11)
            axes[ax_idx].legend(fontsize=10)
            axes[ax_idx].grid(True, alpha=0.3, linestyle='--')
            axes[ax_idx].tick_params(labelsize=10)
            ax_idx += 1

            # Gradient norm
            axes[ax_idx].plot(iterations, gradients, 'red', linewidth=2)
            axes[ax_idx].axhline(y=1.0, color='g', linestyle='--', linewidth=2, label='Clip threshold: 1.0')
            axes[ax_idx].set_title('Gradient Norm over Iterations', fontsize=14, weight='bold')
            axes[ax_idx].set_xlabel('Iteration', fontsize=11)
            axes[ax_idx].set_ylabel('Gradient Norm', fontsize=11)
            axes[ax_idx].legend(fontsize=10)
            axes[ax_idx].grid(True, alpha=0.3, linestyle='--')
            axes[ax_idx].tick_params(labelsize=10)
            ax_idx += 1

            # Learning rate or GPU util
            if has_lr:
                lrs = [self._get_metric(m, 'lr', 'learning_rate', default=0) for m in self.metrics]
                axes[ax_idx].plot(iterations, lrs, 'teal', linewidth=2)
                axes[ax_idx].set_title('Learning Rate Schedule', fontsize=14, weight='bold')
                axes[ax_idx].set_xlabel('Iteration', fontsize=11)
                axes[ax_idx].set_ylabel('Learning Rate', fontsize=11)
                axes[ax_idx].grid(True, alpha=0.3, linestyle='--')
                axes[ax_idx].tick_params(labelsize=10)
            else:
                gpu_util = [self._get_metric(m, 'gpu_util', default=0) for m in self.metrics]
                axes[ax_idx].plot(iterations, gpu_util, 'green', linewidth=2)
                axes[ax_idx].set_title('GPU Utilization', fontsize=14, weight='bold')
                axes[ax_idx].set_xlabel('Iteration', fontsize=11)
                axes[ax_idx].set_ylabel('Utilization (%)', fontsize=11)
                axes[ax_idx].grid(True, alpha=0.3, linestyle='--')
                axes[ax_idx].tick_params(labelsize=10)

            plt.tight_layout()

            output_path = self.run_dir / "training_plots.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()

            return output_path
        except Exception as e:
            print(f"Warning: Could not create training plots: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return None

    def _parse_readme_sections(self, readme: str) -> dict[str, str]:
        """Parse README markdown into sections."""
        sections = {}
        current_section = None
        current_content = []

        for line in readme.split('\n'):
            if line.startswith('## '):
                # Save previous section
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                # Start new section
                current_section = line[3:].strip()
                current_content = []
            elif current_section:
                current_content.append(line)

        # Save last section
        if current_section:
            sections[current_section] = '\n'.join(current_content).strip()

        return sections

    def _estimate_params(self) -> int:
        """Estimate total model parameters."""
        n_embd = self.config['model']['n_embd']
        n_layer = self.config['model']['n_layer']
        n_head = self.config['model']['n_head']
        vocab_size = self.config['model']['vocab_size']
        mlp_mult = self.config['model'].get('mlp_internal_dim_multiplier', 4)

        # Rough estimate
        # Embedding: vocab_size * n_embd
        # Attention: 4 * n_embd * n_embd (Q, K, V, proj)
        # MLP: 2 * n_embd * (mlp_mult * n_embd)
        # These are SHARED across iterations (not multiplied by n_layer)

        embedding_params = vocab_size * n_embd
        attention_params = 4 * n_embd * n_embd
        mlp_params = 2 * n_embd * (mlp_mult * n_embd)

        total = embedding_params + attention_params + mlp_params
        return total

    def _format_duration(self, seconds: float) -> str:
        """Format duration in human-readable format."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours}h {minutes}m {secs}s"

    def _status_icon(self, passed: bool) -> str:
        """Return status icon."""
        return "✓" if passed else "✗"

    def _extract_first_paragraph(self, text: str) -> str:
        """Extract first paragraph or sentence from text, cleaned of markdown."""
        # Clean markdown
        cleaned = self._markdown_to_text(text)

        # Split by double newlines (paragraphs)
        paragraphs = [p.strip() for p in cleaned.split('\n\n') if p.strip()]

        if paragraphs:
            # Return first non-empty paragraph, truncated if too long
            first = paragraphs[0]
            if len(first) > 500:
                # Truncate at sentence boundary
                sentences = first.split('. ')
                if len(sentences) > 1:
                    return sentences[0] + '.'
            return first
        return cleaned[:500]  # Fallback

    def _markdown_to_text(self, markdown_text: str) -> str:
        """Convert markdown to ReportLab-compatible text.

        Simple conversion that handles basic markdown without breaking HTML parsing.
        """
        import re

        # Remove markdown bold/italic (don't convert to HTML to avoid parsing issues)
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', markdown_text)  # **bold** → plain
        text = re.sub(r'\*([^*]+)\*', r'\1', text)  # *italic* → plain

        # Remove markdown links [text](url) → text
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)

        # Remove code blocks ```
        text = re.sub(r'```[^`]*```', '', text, flags=re.DOTALL)

        # Remove inline code `code` → code
        text = re.sub(r'`([^`]+)`', r'\1', text)

        # Remove headers ## → plain
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)

        # Clean up excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = text.strip()

        # Escape special chars for ReportLab
        text = text.replace('&', '&amp;')
        text = text.replace('<', '&lt;')
        text = text.replace('>', '&gt;')

        return text


def main():
    parser = argparse.ArgumentParser(description="Generate PDF status report for BDH experiment")
    parser.add_argument(
        '--run',
        type=Path,
        required=True,
        help='Path to experiment run directory (e.g., experiments/BDH_v12_Unified_Dataset/runs/20251118_162424)'
    )

    args = parser.parse_args()

    if not args.run.exists():
        print(f"Error: Run directory not found: {args.run}", file=sys.stderr)
        sys.exit(1)

    print(f"Generating report for: {args.run}")

    generator = ExperimentReportGenerator(args.run)
    output_path = generator.generate()

    print(f"✓ Report generated: {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == '__main__':
    main()
