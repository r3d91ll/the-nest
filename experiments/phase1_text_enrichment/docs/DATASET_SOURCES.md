# Phase 1 Text Enrichment Dataset Sources

**Experiment Goal**: Train 16×1024 BDH on college-graduate semantic richness (text-only, no ARC visual contamination)

**Target**: 90-100M tokens total

---

## Benchmark Datasets (Split 30% Train / 70% Finetune)

### Training Benchmarks (4M tokens, 30% splits)
- **MATH** (630K): Competition mathematics
- **gsm8k** (1.3M): Math word problems
- **ethics** (1.9M): Moral reasoning
- **folio** (94K): First-order logic
- **mbpp** (88K): Code algorithms
- **logic_reasoning** (45K): Syllogisms
- **prontoqa** (14K): Logic proofs

### Fine-tuning Benchmarks (9.5M tokens, 70% splits)
- Same datasets, held-out 70% splits

### Zero-Shot Validation (NEVER seen during training/finetuning)
- **LSAT** (30K): Legal reasoning (test generalization from Constitution/Federalist Papers)
- **HellaSwag** (8.7M): Common sense reasoning
- **MMLU** (6.8M): General knowledge (57 subjects)
- **HumanEval** (118K): Code generation
- **WinoGrande** (121K): Pronoun resolution

---

## Project Gutenberg Books (~40-50M tokens)

### Philosophy (~8M tokens)
- [ ] Critique of Pure Reason - Immanuel Kant
- [ ] The Republic - Plato (translated by Benjamin Jowett)
- [ ] The Ethics of Aristotle - Aristotle (translated by D.P. Chase)
- [ ] On Liberty - John Stuart Mill
- [ ] The Problems of Philosophy - Bertrand Russell
- [ ] Ethics - Benedictus de Spinoza (translated by R.H.M. Elwes)
- [ ] Discourse on the Method - René Descartes

### Political Philosophy & Law (~3M tokens)
- [ ] The United States Constitution
- [ ] The United States Bill of Rights
- [ ] The Declaration of Independence - Thomas Jefferson
- [ ] The Federalist Papers - Hamilton, Jay, Madison
- [ ] The Common Law - Oliver Wendell Holmes
- [ ] The Magna Carta
- [ ] John Marshall and the Constitution - Corwin

### Literature (~15M tokens)
- [ ] Complete Works of William Shakespeare (~5M)
- [ ] Moby Dick; Or, The Whale - Herman Melville
- [ ] A Tale of Two Cities - Charles Dickens
- [ ] The Count of Monte Cristo - Alexandre Dumas
- [ ] Alice's Adventures in Wonderland - Lewis Carroll
- [ ] Beowulf: An Anglo-Saxon Epic Poem (translated by J. Lesslie Hall)

### Science (~3M tokens)
- [ ] The Evolution of Man - Ernst Haeckel
- [ ] On the Origin of Species - Charles Darwin
- [ ] The Descent of Man - Charles Darwin

### Mathematics (~8M tokens)

**Geometry & Proofs**:
- [ ] Euclid's Elements (all 13 books)

**Calculus & Analysis**:
- [ ] Principia Mathematica - Isaac Newton (calculus, physics)
- [ ] **[TODO]**: Find open-source calculus textbook (Stewart, Thomas, or equivalent)
- [ ] The Analytical Theory of Heat - Joseph Fourier

**Statistics & Probability**:
- [ ] **[TODO]**: Find intro statistics textbook

**Logic & Foundations**:
- [ ] Principia Mathematica - Whitehead & Russell (symbolic logic, set theory)
- [ ] The Laws of Thought - George Boole (Boolean algebra)

### Computer Science (~5M tokens)

**Programming Fundamentals**:
- [ ] **[TODO]**: The C Programming Language - Kernighan & Ritchie (if open-source available)
- [ ] **[TODO]**: C programming tutorial/textbook (open-source alternative)
- [ ] **[TODO]**: Assembly language fundamentals

**Computer Architecture**:
- [ ] **[TODO]**: Computer architecture basics
- [ ] **[TODO]**: Operating systems concepts (if available)

**Algorithms & Data Structures**:
- [ ] **[TODO]**: Algorithms textbook (TAOCP excerpts if available, or open alternative)
- [ ] **[TODO]**: Data structures fundamentals

---

## Wikipedia Articles (40-50M tokens)

### Mathematics (10M tokens)
**Core Areas**:
- Calculus, Real Analysis, Complex Analysis
- Linear Algebra, Abstract Algebra
- Topology, Differential Geometry
- Number Theory, Graph Theory
- Combinatorics, Discrete Mathematics
- Mathematical Logic, Set Theory, Category Theory

**Specific Articles** (examples):
- Fundamental theorem of calculus
- Real number
- Derivative, Integral
- Group theory, Ring theory, Field theory
- Metric space, Topological space
- Prime number, Riemann hypothesis

### Physics (8M tokens)
**Core Areas**:
- Classical Mechanics
- Electromagnetism
- Quantum Mechanics, Quantum Field Theory
- Special Relativity, General Relativity
- Statistical Mechanics, Thermodynamics
- Particle Physics

**Specific Articles**:
- Newton's laws of motion
- Maxwell's equations
- Schrödinger equation
- Einstein field equations
- Standard Model

### Computer Science (7M tokens)
**Core Areas**:
- Algorithms, Data Structures
- Computational Complexity Theory
- Computability Theory, Automata Theory
- Programming Language Theory, Type Systems
- Cryptography, Information Theory
- Machine Learning, Artificial Intelligence

**Specific Articles**:
- Big O notation
- P vs NP problem
- Turing machine
- Lambda calculus
- RSA algorithm
- Shannon's theorem

### Philosophy (5M tokens)
**Core Areas**:
- Epistemology, Metaphysics
- Ethics, Moral Philosophy
- Philosophy of Mind, Philosophy of Science
- Logic, Philosophy of Language
- Political Philosophy

**Specific Articles**:
- Epistemology
- Metaphysics
- Utilitarianism
- Deontology
- Mind-body problem
- Scientific method

### Life Sciences (5M tokens)
**Core Areas**:
- Molecular Biology, Genetics
- Evolution, Natural Selection
- Neuroscience, Cognitive Science
- Ecology, Systems Biology

**Specific Articles**:
- DNA, RNA, Protein
- Gene, Genome
- Evolution, Speciation
- Neuron, Synapse
- Ecosystem

### Other (5-10M tokens)
- Economics, Game Theory
- Linguistics, Cognitive Psychology
- History of Science, History of Mathematics

---

## Dataset Processing Pipeline

1. **Download**: Fetch all books from Project Gutenberg API
2. **Clean**: Remove Project Gutenberg headers/footers, boilerplate
3. **Format**: Convert to UTF-8 plain text
4. **Deduplicate**: Remove exact duplicate paragraphs
5. **Split Benchmarks**: 30% train, 70% finetune (deterministic random seed)
6. **Combine**: Merge into single training corpus
7. **Validate**: Check sizes, encoding, quality

---

## Expected Final Sizes

```
Training Corpus (~90-100M tokens):
  Benchmarks (30%):        4M
  Gutenberg:              45M
  Wikipedia:              45M

Fine-tuning Corpus (~10M tokens):
  Benchmarks (70%):        9.5M

Validation (zero-shot):
  LSAT, HellaSwag, MMLU, HumanEval, WinoGrande
```

---

## ✅ FOUND: Open-Source Textbooks

### Mathematics Textbooks

**Calculus** (~3-5M tokens):
- [x] **Gilbert Strang's Calculus** (MIT OpenCourseWare)
  - URL: https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/
  - License: MIT OCW open license (educational use)
  - PDF available: Full textbook + Study Guide + Instructor's Manual
  - Covers: Single variable and multivariable calculus

- [x] **OpenStax Calculus (Volumes 1-3)**
  - URL: https://openstax.org/subjects/math
  - License: CC BY-NC-SA 4.0 (restrictive, but usable for research)
  - Alternative to Strang if needed

**Statistics** (~2M tokens):
- [x] **OpenStax Introductory Statistics**
  - URL: https://openstax.org/details/books/introductory-statistics
  - License: CC BY 4.0 (fully open!)
  - Covers: Probability, distributions, hypothesis testing, inference

### Computer Science Textbooks

**C Programming** (~2-3M tokens):
- [x] **Beej's Guide to C Programming**
  - URL: https://beej.us/guide/bgc/
  - Source: https://github.com/beejjorgensen/bgc
  - License: Free online, actively maintained
  - Target: College students learning C for OS/networking courses
  - Covers: C fundamentals, pointers, memory, syntax

**Assembly Language** (~1M tokens):
- [x] **A Fundamental Introduction to x86 Assembly** (Nayuki)
  - URL: https://www.nayuki.io/page/a-fundamental-introduction-to-x86-assembly-programming
  - License: Free online tutorial
  - Covers: x86 instruction set, registers, assembly basics

**Computer Architecture** (~3M tokens):
- [x] **NAND2Tetris: The Elements of Computing Systems**
  - URL: https://www.nand2tetris.org/
  - Book: "Building a Modern Computer from First Principles"
  - License: Free and open-source for non-profit use
  - Archive: https://archive.org/details/nand2tetris
  - Covers: Building computer from logic gates → operating system
  - Perfect for foundational architecture concepts!

**Python Programming** (~2M tokens, optional - for later phases):
- [x] **OpenStax Introduction to Python Programming** (2024 release)
  - URL: https://openstax.org/subjects/math (under CS section)
  - License: Likely CC BY
  - Target: CS, data science, related fields

### Resources Used:
- ✅ Project Gutenberg (https://www.gutenberg.org)
- ✅ OpenStax (https://openstax.org)
- ✅ MIT OpenCourseWare (https://ocw.mit.edu)
- ✅ Internet Archive (archive.org)
- ✅ Beej's Guides (https://beej.us)

---

**Status**: In Progress
**Last Updated**: November 1, 2025
