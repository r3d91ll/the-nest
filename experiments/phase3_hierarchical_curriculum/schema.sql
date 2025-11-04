-- ============================================================================
-- Phase 3: Hierarchical Sparse Curriculum - PostgreSQL Schema
-- ============================================================================
--
-- This schema stores 10,000 pre-training iterations with:
-- 1. BIOMIMETIC ARITHMETIC PRIMITIVE (how animals learn to count)
--    - Character occurrence counting in text
--    - 4 operations cycle: ×, -, +, ÷ (every 4 iterations)
--    - Accumulated count (N) persists across iterations
--    - Edge cases embraced: negatives, overflow, division by zero
-- 2. Hierarchical structure (characters → syllables → words → ... → documents)
-- 3. Specialization tracking (base corpus vs domain-specific bursts)
-- 4. Pedagogy metadata
--
-- Storage: ~50-60 GB in RAM (PostgreSQL on Unix socket)
-- Access: Near-file-system speed with full SQL query capability
--
-- Created: 2025-11-04
-- Updated: 2025-11-04 (Added arithmetic primitive)
-- ============================================================================

-- Drop existing tables (for clean schema updates)
DROP TABLE IF EXISTS iteration_documents CASCADE;
DROP TABLE IF EXISTS iteration_paragraphs CASCADE;
DROP TABLE IF EXISTS iteration_sentences CASCADE;
DROP TABLE IF EXISTS iteration_words CASCADE;
DROP TABLE IF EXISTS iteration_syllables CASCADE;
DROP TABLE IF EXISTS iteration_characters CASCADE;
DROP TABLE IF EXISTS iterations CASCADE;
DROP TABLE IF EXISTS specializations CASCADE;
DROP TABLE IF EXISTS pedagogy_metadata CASCADE;

-- ============================================================================
-- Core Metadata Tables
-- ============================================================================

-- Pedagogy metadata (training strategy)
CREATE TABLE pedagogy_metadata (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    layer0_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    layer0_strategy TEXT NOT NULL DEFAULT 'top_k_activation',
    layer0_k INTEGER NOT NULL DEFAULT 256,
    curriculum_type TEXT NOT NULL DEFAULT 'hierarchical_progressive',
    training_approach TEXT NOT NULL DEFAULT 'hierarchical_sparse_activation',
    notes TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Specialization definitions (domain-specific training bursts)
CREATE TABLE specializations (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    target_iterations INTEGER NOT NULL,  -- How many iterations for this specialization
    order_index INTEGER NOT NULL,        -- Sequence in training (1 = Logic, 2 = Math, etc.)
    corpus_sources TEXT[],               -- Sources for this specialization
    notes TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);

-- ============================================================================
-- Iteration Table (10,000 rows)
-- ============================================================================

CREATE TABLE iterations (
    -- Identity
    iteration_id SERIAL PRIMARY KEY,
    iteration_number INTEGER NOT NULL UNIQUE,  -- 1-10,000

    -- BIOMIMETIC ARITHMETIC PRIMITIVE (how animals learn to count)
    -- Operation cycles every 4 iterations: multiply, subtract, add, divide
    operation_type TEXT NOT NULL CHECK (operation_type IN ('multiply', 'subtract', 'add', 'divide')),

    -- Tracked character for this iteration (which char we're counting occurrences of)
    tracked_char_byte INTEGER NOT NULL CHECK (tracked_char_byte >= 0 AND tracked_char_byte <= 255),

    -- Arithmetic state
    accumulated_count INTEGER NOT NULL,      -- N at START of iteration (persists across iterations)
    char_occurrence_count INTEGER NOT NULL,  -- How many times tracked_char appeared in text
    operation_result INTEGER NOT NULL,       -- N AFTER operation (becomes next iteration's accumulated_count)

    -- Edge case handling
    had_overflow BOOLEAN NOT NULL DEFAULT FALSE,    -- Multiplication exceeded bounds
    went_negative BOOLEAN NOT NULL DEFAULT FALSE,   -- Subtraction went below zero
    division_floor INTEGER,                         -- Result of integer division (if applicable)
    recovery_action TEXT,                           -- How we recovered from edge case (e.g., "+1 to avoid zero")

    -- Counting Primitive (LEGACY - kept for compatibility)
    char_start_offset INTEGER NOT NULL,  -- 0-9 (cycles every 10 iterations)
    repetition_count INTEGER NOT NULL,   -- 1-10,000 (monotonically increasing)

    -- Specialization tracking
    specialization_id INTEGER REFERENCES specializations(id),
    is_base_corpus BOOLEAN NOT NULL DEFAULT TRUE,  -- FALSE for specialization iterations

    -- Curriculum state
    curriculum_level INTEGER NOT NULL DEFAULT 0,  -- For progressive curriculum tracking

    -- Metadata
    created_at TIMESTAMP NOT NULL DEFAULT NOW(),

    -- Constraints
    CHECK (iteration_number >= 1 AND iteration_number <= 10000),
    CHECK (char_start_offset >= 0 AND char_start_offset <= 9),
    CHECK (repetition_count = iteration_number),  -- Legacy consistency
    CHECK (operation_type = CASE (iteration_number - 1) % 4
        WHEN 0 THEN 'multiply'
        WHEN 1 THEN 'subtract'
        WHEN 2 THEN 'add'
        WHEN 3 THEN 'divide'
    END)  -- Enforce operation cycling
);

CREATE INDEX idx_iterations_number ON iterations(iteration_number);
CREATE INDEX idx_iterations_specialization ON iterations(specialization_id);
CREATE INDEX idx_iterations_base_corpus ON iterations(is_base_corpus);
CREATE INDEX idx_iterations_operation ON iterations(operation_type);

-- ============================================================================
-- Level 1: Characters (256 primitives per iteration)
-- ============================================================================

CREATE TABLE iteration_characters (
    id SERIAL PRIMARY KEY,
    iteration_id INTEGER NOT NULL REFERENCES iterations(iteration_id) ON DELETE CASCADE,

    -- Character data
    char_byte INTEGER NOT NULL,  -- 0-255 (byte value)
    char_position INTEGER NOT NULL,  -- Position in this iteration's character order

    -- Repetition (implements counting primitive)
    repetition_index INTEGER NOT NULL,  -- Which repetition (1 to repetition_count)

    -- Metadata
    CHECK (char_byte >= 0 AND char_byte <= 255),
    CHECK (char_position >= 0 AND char_position <= 255),
    CHECK (repetition_index >= 1)
);

CREATE INDEX idx_chars_iteration ON iteration_characters(iteration_id);
CREATE INDEX idx_chars_byte ON iteration_characters(char_byte);

-- ============================================================================
-- Level 2: Syllables
-- ============================================================================
--
-- CRITICAL: First syllable (position 0) is the ARITHMETIC OPERATION MARKER
-- Examples: "×3" (multiply by 3), "-2" (subtract 2), "+5" (add 5), "÷2" (divide by 2)
-- This teaches the model the relationship between operation symbol and arithmetic result
--
-- Remaining syllables are extracted from vocabulary as normal

CREATE TABLE iteration_syllables (
    id SERIAL PRIMARY KEY,
    iteration_id INTEGER NOT NULL REFERENCES iterations(iteration_id) ON DELETE CASCADE,

    -- Syllable data
    syllable TEXT NOT NULL,
    syllable_position INTEGER NOT NULL,  -- Position in this iteration's syllable list (0 = operation marker)

    -- Arithmetic operation marker (only for position 0)
    is_operation_marker BOOLEAN NOT NULL DEFAULT FALSE,  -- TRUE if this is the first syllable

    -- Source tracking
    from_word TEXT,  -- Which word this syllable came from (NULL for operation marker)

    -- Metadata
    CHECK (length(syllable) >= 1)
);

CREATE INDEX idx_syllables_iteration ON iteration_syllables(iteration_id);
CREATE INDEX idx_syllables_text ON iteration_syllables(syllable);

-- ============================================================================
-- Level 3: Words (Vocabulary Priming)
-- ============================================================================

CREATE TABLE iteration_words (
    id SERIAL PRIMARY KEY,
    iteration_id INTEGER NOT NULL REFERENCES iterations(iteration_id) ON DELETE CASCADE,

    -- Word data
    word TEXT NOT NULL,
    word_position INTEGER NOT NULL,

    -- Grammar classification (implicit via grouping)
    grammar_group INTEGER NOT NULL,  -- 1=nouns, 2=verbs, 3=adjectives, etc.
    is_oov BOOLEAN NOT NULL DEFAULT FALSE,  -- Out-of-vocabulary (from 10k OOV list)

    -- Source tracking
    source_corpus TEXT,  -- Which corpus this word came from

    -- Metadata
    CHECK (length(word) >= 1),
    CHECK (grammar_group >= 1 AND grammar_group <= 10)
);

CREATE INDEX idx_words_iteration ON iteration_words(iteration_id);
CREATE INDEX idx_words_text ON iteration_words(word);
CREATE INDEX idx_words_grammar ON iteration_words(grammar_group);

-- ============================================================================
-- Level 4: Sentences (Contextual Examples)
-- ============================================================================

CREATE TABLE iteration_sentences (
    id SERIAL PRIMARY KEY,
    iteration_id INTEGER NOT NULL REFERENCES iterations(iteration_id) ON DELETE CASCADE,

    -- Sentence data
    sentence TEXT NOT NULL,
    sentence_position INTEGER NOT NULL,

    -- Grammar focus
    grammar_focus INTEGER NOT NULL,  -- Which grammar group this sentence demonstrates

    -- Source tracking
    source_corpus TEXT,

    -- Metadata
    token_count INTEGER,  -- Approximate token count
    CHECK (length(sentence) >= 1)
);

CREATE INDEX idx_sentences_iteration ON iteration_sentences(iteration_id);
CREATE INDEX idx_sentences_grammar ON iteration_sentences(grammar_focus);

-- ============================================================================
-- Level 5: Paragraphs (Progressive Complexity)
-- ============================================================================

CREATE TABLE iteration_paragraphs (
    id SERIAL PRIMARY KEY,
    iteration_id INTEGER NOT NULL REFERENCES iterations(iteration_id) ON DELETE CASCADE,

    -- Paragraph data
    paragraph TEXT NOT NULL,
    paragraph_position INTEGER NOT NULL,

    -- Complexity tracking
    abstraction_level INTEGER NOT NULL,  -- 1=concrete, 5=abstract

    -- Source tracking
    source_corpus TEXT,
    source_title TEXT,  -- Book/article title

    -- Metadata
    token_count INTEGER,
    CHECK (length(paragraph) >= 1),
    CHECK (abstraction_level >= 1 AND abstraction_level <= 5)
);

CREATE INDEX idx_paragraphs_iteration ON iteration_paragraphs(iteration_id);
CREATE INDEX idx_paragraphs_abstraction ON iteration_paragraphs(abstraction_level);

-- ============================================================================
-- Level 6: Documents (Mastery Level)
-- ============================================================================

CREATE TABLE iteration_documents (
    id SERIAL PRIMARY KEY,
    iteration_id INTEGER NOT NULL REFERENCES iterations(iteration_id) ON DELETE CASCADE,

    -- Document data
    document_text TEXT NOT NULL,
    document_position INTEGER NOT NULL,

    -- Document metadata
    document_type TEXT NOT NULL,  -- 'chapter', 'article', 'proof', 'code', etc.
    source_title TEXT NOT NULL,
    source_author TEXT,

    -- Complexity
    mastery_level INTEGER NOT NULL,  -- 1-6 (undergraduate → graduate)

    -- Source tracking
    source_corpus TEXT,

    -- Metadata
    token_count INTEGER,
    CHECK (length(document_text) >= 100),  -- Minimum length for documents
    CHECK (mastery_level >= 1 AND mastery_level <= 6)
);

CREATE INDEX idx_documents_iteration ON iteration_documents(iteration_id);
CREATE INDEX idx_documents_type ON iteration_documents(document_type);
CREATE INDEX idx_documents_mastery ON iteration_documents(mastery_level);

-- ============================================================================
-- Helper Views
-- ============================================================================

-- View: Complete iteration with all levels
CREATE VIEW v_iteration_complete AS
SELECT
    i.iteration_number,
    i.char_start_offset,
    i.repetition_count,
    i.is_base_corpus,
    s.name as specialization_name,
    COUNT(DISTINCT c.id) as char_count,
    COUNT(DISTINCT sy.id) as syllable_count,
    COUNT(DISTINCT w.id) as word_count,
    COUNT(DISTINCT se.id) as sentence_count,
    COUNT(DISTINCT p.id) as paragraph_count,
    COUNT(DISTINCT d.id) as document_count
FROM iterations i
LEFT JOIN specializations s ON i.specialization_id = s.id
LEFT JOIN iteration_characters c ON i.iteration_id = c.iteration_id
LEFT JOIN iteration_syllables sy ON i.iteration_id = sy.iteration_id
LEFT JOIN iteration_words w ON i.iteration_id = w.iteration_id
LEFT JOIN iteration_sentences se ON i.iteration_id = se.iteration_id
LEFT JOIN iteration_paragraphs p ON i.iteration_id = p.iteration_id
LEFT JOIN iteration_documents d ON i.iteration_id = d.iteration_id
GROUP BY i.iteration_id, i.iteration_number, i.char_start_offset, i.repetition_count,
         i.is_base_corpus, s.name;

-- View: Specialization summary
CREATE VIEW v_specialization_summary AS
SELECT
    s.name,
    s.target_iterations,
    COUNT(i.iteration_id) as actual_iterations,
    MIN(i.iteration_number) as first_iteration,
    MAX(i.iteration_number) as last_iteration
FROM specializations s
LEFT JOIN iterations i ON s.id = i.specialization_id
GROUP BY s.id, s.name, s.target_iterations
ORDER BY s.order_index;

-- View: Counting primitive progression
CREATE VIEW v_counting_progression AS
SELECT
    iteration_number,
    char_start_offset,
    repetition_count,
    iteration_number % 10 as expected_offset,
    (char_start_offset = (iteration_number - 1) % 10) as offset_correct
FROM iterations
ORDER BY iteration_number;

-- ============================================================================
-- Functions
-- ============================================================================

-- Function: Get complete iteration data (all levels)
CREATE OR REPLACE FUNCTION get_iteration_data(iter_num INTEGER)
RETURNS TABLE (
    level TEXT,
    content TEXT,
    metadata JSONB
) AS $$
BEGIN
    -- Characters
    RETURN QUERY
    SELECT
        'character'::TEXT,
        chr(c.char_byte)::TEXT,
        jsonb_build_object(
            'position', c.char_position,
            'repetition', c.repetition_index,
            'byte_value', c.char_byte
        )
    FROM iteration_characters c
    JOIN iterations i ON c.iteration_id = i.iteration_id
    WHERE i.iteration_number = iter_num
    ORDER BY c.repetition_index, c.char_position;

    -- Syllables
    RETURN QUERY
    SELECT
        'syllable'::TEXT,
        sy.syllable,
        jsonb_build_object('position', sy.syllable_position, 'from_word', sy.from_word)
    FROM iteration_syllables sy
    JOIN iterations i ON sy.iteration_id = i.iteration_id
    WHERE i.iteration_number = iter_num
    ORDER BY sy.syllable_position;

    -- Words
    RETURN QUERY
    SELECT
        'word'::TEXT,
        w.word,
        jsonb_build_object('position', w.word_position, 'grammar_group', w.grammar_group, 'is_oov', w.is_oov)
    FROM iteration_words w
    JOIN iterations i ON w.iteration_id = i.iteration_id
    WHERE i.iteration_number = iter_num
    ORDER BY w.word_position;

    -- Sentences
    RETURN QUERY
    SELECT
        'sentence'::TEXT,
        se.sentence,
        jsonb_build_object('position', se.sentence_position, 'grammar_focus', se.grammar_focus)
    FROM iteration_sentences se
    JOIN iterations i ON se.iteration_id = i.iteration_id
    WHERE i.iteration_number = iter_num
    ORDER BY se.sentence_position;

    -- Paragraphs
    RETURN QUERY
    SELECT
        'paragraph'::TEXT,
        p.paragraph,
        jsonb_build_object('position', p.paragraph_position, 'abstraction_level', p.abstraction_level, 'source', p.source_title)
    FROM iteration_paragraphs p
    JOIN iterations i ON p.iteration_id = i.iteration_id
    WHERE i.iteration_number = iter_num
    ORDER BY p.paragraph_position;

    -- Documents
    RETURN QUERY
    SELECT
        'document'::TEXT,
        d.document_text,
        jsonb_build_object('position', d.document_position, 'type', d.document_type, 'title', d.source_title, 'mastery_level', d.mastery_level)
    FROM iteration_documents d
    JOIN iterations i ON d.iteration_id = i.iteration_id
    WHERE i.iteration_number = iter_num
    ORDER BY d.document_position;
END;
$$ LANGUAGE plpgsql;

-- Function: Validate counting primitive consistency
CREATE OR REPLACE FUNCTION validate_counting_primitive()
RETURNS TABLE (
    iteration_number INTEGER,
    issue TEXT
) AS $$
BEGIN
    -- Check char_start_offset cycles correctly
    RETURN QUERY
    SELECT
        i.iteration_number,
        'char_start_offset does not match expected cycle' as issue
    FROM iterations i
    WHERE i.char_start_offset != (i.iteration_number - 1) % 10;

    -- Check repetition_count matches iteration_number
    RETURN QUERY
    SELECT
        i.iteration_number,
        'repetition_count does not match iteration_number' as issue
    FROM iterations i
    WHERE i.repetition_count != i.iteration_number;

    -- Check character repetitions exist
    RETURN QUERY
    SELECT
        i.iteration_number,
        'missing character repetitions' as issue
    FROM iterations i
    LEFT JOIN (
        SELECT iteration_id, MAX(repetition_index) as max_rep
        FROM iteration_characters
        GROUP BY iteration_id
    ) c ON i.iteration_id = c.iteration_id
    WHERE c.max_rep IS NULL OR c.max_rep != i.repetition_count;
END;
$$ LANGUAGE plpgsql;

-- ============================================================================
-- Initial Data: Pedagogy and Specializations
-- ============================================================================

-- Insert pedagogy metadata
INSERT INTO pedagogy_metadata (name, description, layer0_enabled, layer0_strategy, layer0_k, curriculum_type, training_approach, notes)
VALUES (
    'Phase 3: Hierarchical Sparse Activation',
    'Layer 0 constraint (256 active neurons, spatially unconstrained) + hierarchical curriculum with counting primitive',
    TRUE,
    'top_k_activation',
    256,
    'hierarchical_progressive',
    'hierarchical_sparse_activation',
    '10,000 iteration pre-training for foundational skills. Counting taught via character order variation and repetition.'
);

-- Insert specialization definitions (order matters)
INSERT INTO specializations (name, description, target_iterations, order_index, corpus_sources, notes) VALUES
('Logic', 'Formal logic, proof systems, symbolic reasoning', 500, 1, ARRAY['logic_textbooks', 'proof_systems', 'symbolic_logic'], 'Foundational reasoning primitives'),
('Mathematics', 'Arithmetic, algebra, calculus, linear algebra', 800, 2, ARRAY['khan_academy', 'calculus_texts', 'linear_algebra'], 'Numerical and symbolic math operations'),
('Reason & Critical Thinking', 'Argumentation, fallacies, epistemology', 400, 3, ARRAY['critical_thinking_texts', 'philosophy_reasoning'], 'Meta-reasoning about reasoning'),
('Ethics & AI Safety', 'Moral philosophy, AI alignment, safety principles', 400, 4, ARRAY['ethics_texts', 'ai_safety_papers', 'alignment_research'], 'Foundational values and safety awareness'),
('Civics & Governance', 'Political systems, law, social contracts', 300, 5, ARRAY['civics_texts', 'government_docs', 'legal_texts'], 'Social and institutional understanding'),
('Programming Basics', 'Python, C++, algorithms, data structures', 600, 6, ARRAY['python_docs', 'cpp_docs', 'algorithm_texts'], 'Code literacy and computational thinking');

-- ============================================================================
-- Comments
-- ============================================================================

COMMENT ON TABLE iterations IS 'Core iteration table: 10,000 pre-training iterations with counting primitive tracking';
COMMENT ON TABLE iteration_characters IS 'Level 1: 256 character primitives per iteration, repeated N times for counting';
COMMENT ON TABLE iteration_syllables IS 'Level 2: Syllables extracted from vocabulary';
COMMENT ON TABLE iteration_words IS 'Level 3: Vocabulary priming with implicit grammar grouping';
COMMENT ON TABLE iteration_sentences IS 'Level 4: Contextual sentence examples';
COMMENT ON TABLE iteration_paragraphs IS 'Level 5: Progressive complexity paragraphs';
COMMENT ON TABLE iteration_documents IS 'Level 6: Mastery-level documents (chapters, proofs, articles)';

COMMENT ON COLUMN iterations.char_start_offset IS 'Starting character position offset (0-9, cycles every 10 iterations)';
COMMENT ON COLUMN iterations.repetition_count IS 'Number of times to repeat character sequence (1-10,000, teaches counting)';
COMMENT ON COLUMN iteration_characters.repetition_index IS 'Which repetition of the character sequence (1 to repetition_count)';
COMMENT ON COLUMN iteration_words.grammar_group IS 'Implicit grammar grouping: 1=nouns, 2=verbs, 3=adjectives, etc.';

-- ============================================================================
-- Grants (if using dedicated training user)
-- ============================================================================

-- GRANT SELECT ON ALL TABLES IN SCHEMA public TO bdh_training_user;
-- GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO bdh_training_user;

-- ============================================================================
-- Usage Examples
-- ============================================================================

/*
-- Get complete data for iteration 42:
SELECT * FROM get_iteration_data(42);

-- Check counting primitive consistency:
SELECT * FROM validate_counting_primitive();

-- View iteration summary:
SELECT * FROM v_iteration_complete WHERE iteration_number BETWEEN 1 AND 100;

-- View specialization distribution:
SELECT * FROM v_specialization_summary;

-- Get all Logic specialization iterations:
SELECT i.iteration_number, i.char_start_offset, i.repetition_count
FROM iterations i
JOIN specializations s ON i.specialization_id = s.id
WHERE s.name = 'Logic'
ORDER BY i.iteration_number;

-- Verify character repetition for iteration 5:
SELECT char_byte, char_position, repetition_index
FROM iteration_characters
WHERE iteration_id = (SELECT iteration_id FROM iterations WHERE iteration_number = 5)
ORDER BY repetition_index, char_position;
*/
