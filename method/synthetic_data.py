#!/usr/bin/env python3
"""
Synthetic text data generator for training when HuggingFace hub is unavailable.
Generates coherent-ish English text using n-gram statistics from a small corpus.
"""

import os
import random
import argparse
from pathlib import Path


# Small word-level corpus for generating realistic text
_SEED_CORPUS = """
the quick brown fox jumps over the lazy dog a long time ago there lived a king
who was known for his wisdom and kindness the king had a beautiful daughter and a
wise old advisor one day a young prince arrived at the castle seeking adventure
the prince asked the king for permission to marry his daughter the king said you
must prove yourself worthy by completing three tasks the first task was to find
a rare flower in the enchanted forest the second task was to solve a riddle that
had stumped scholars for centuries the third task was to defeat a dragon that had
been terrorizing the kingdom the prince accepted the challenges and set out on
his quest in the forest he met a talking owl who gave him a magical map the map
led him to the flower but it was guarded by a giant the prince used his wit to
outsmart the giant and obtained the flower next he traveled to the library of
ancient knowledge where the riddle awaited the riddle was what walks on four legs
in the morning two legs at noon and three legs in the evening the prince thought
deeply and answered a human baby crawls then walks with two legs and finally
walks with a cane in old age the scholars were amazed and the second task was
complete for the third task the prince prepared carefully he forged a special
sword and trained with the best knights finally the day came to face the dragon
the battle was fierce but the prince was brave he thrust his sword into the
dragon and the beast fell the kingdom was saved and the prince returned victorious
the king welcomed him back and announced that his daughter had chosen him as her
husband the wedding was held with great celebration and they lived happily ever
after the end of the story but there is more to tell about the adventures that
followed the young couple traveled the world together learning about different
cultures and meeting interesting people they built schools and hospitals and
helped the poor and the sick they were beloved by all who knew them and their
name became synonymous with goodness and justice years later when their children
were grown they retired to a beautiful cottage by the sea where they spent their
days reading and walking on the beach and watching the sunset over the water
they remembered their adventures with fondness and joy knowing that they had
lived a life worth living and made the world a better place
"""


def build_ngram_model(corpus: str, n: int = 3):
    """Build n-gram transition probabilities from corpus text."""
    words = corpus.split()
    model = {}
    for i in range(len(words) - n):
        key = tuple(words[i:i+n])
        next_word = words[i+n]
        if key not in model:
            model[key] = []
        model[key].append(next_word)
    return model


def generate_text_ngram(model, max_words: int = 1000, seed: str = None):
    """Generate text using n-gram model with random walk."""
    words = (seed or "the quick brown fox").split()
    generated = list(words)

    for _ in range(max_words):
        key = tuple(generated[-3:])
        if key in model:
            next_word = random.choice(model[key])
            generated.append(next_word)
        else:
            # Fallback: random word from model
            key = random.choice(list(model.keys()))
            generated.extend(key)
            if len(generated) >= max_words:
                break

    text = ' '.join(generated)
    # Sentence-like formatting
    text = text.replace(' . ', '. ')
    text = text.replace(' , ', ', ')
    text = text.replace(' ? ', '? ')
    text = text.replace(' ! ', '! ')
    return text


def generate_repeating_patterns(base_text: str, n_repeat: int = 10) -> list:
    """Generate repeating text with variation for diversity."""
    texts = []
    for i in range(n_repeat):
        # Slight variation by re-splitting and rejoining with shuffling
        words = base_text.split()
        random.shuffle(words)
        texts.append(' '.join(words))
    return texts


class SyntheticTextDataset:
    """
    Iterable dataset that generates synthetic English text.
    Used as fallback when HuggingFace datasets are unavailable.
    """

    def __init__(self, seq_len: int, vocab_size: int = 50257, seed: int = 42,
                 tokenizer=None):
        self.seq_len = seq_len
        self.seed = seed
        self.tokenizer = tokenizer

        # Build n-gram model
        self.ngram_model = build_ngram_model(_SEED_CORPUS, n=3)

        # Generate large corpus of synthetic text
        self._corpus = []
        self._generate_corpus(target_chars=10_000_000)  # ~10MB of text

        random.seed(seed)

    def _generate_corpus(self, target_chars: int):
        """Generate enough text to fill the corpus."""
        current_chars = 0
        while current_chars < target_chars:
            text = generate_text_ngram(self.ngram_model, max_words=500)
            self._corpus.append(text)
            current_chars += len(text) + 1

    def __iter__(self):
        """Yield tokenized sequences of length seq_len."""
        random.seed(self.seed)
        random.shuffle(self._corpus)

        buffer = []
        for text in self._corpus:
            if self.tokenizer:
                tokens = self.tokenizer.encode(text, add_special_tokens=False)
            else:
                # Simple character-based tokenization fallback
                tokens = [ord(c) % 50000 for c in text]

            buffer.extend(tokens)

            while len(buffer) >= self.seq_len:
                seq = buffer[:self.seq_len]
                yield seq
                buffer = buffer[self.seq_len:]


def create_synthetic_data_files(output_dir: str, n_files: int = 100,
                                  lines_per_file: int = 100):
    """Create text files that can be used with HuggingFace datasets."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    ngram_model = build_ngram_model(_SEED_CORPUS, n=3)

    for f_idx in range(n_files):
        lines = []
        for _ in range(lines_per_file):
            text = generate_text_ngram(ngram_model, max_words=50)
            lines.append(text)
        file_path = output_path / f"text_{f_idx:04d}.txt"
        file_path.write_text('\n'.join(lines) + '\n')
        print(f"Written: {file_path} ({file_path.stat().st_size} bytes)")

    # Create a metadata file
    import json
    meta = {
        'description': 'Synthetic text dataset for LSSAR training fallback',
        'n_files': n_files,
        'lines_per_file': lines_per_file,
        'total_lines': n_files * lines_per_file,
    }
    (output_path / 'metadata.json').write_text(json.dumps(meta, indent=2))
    print(f"Total files: {n_files}, Total lines: {n_files * lines_per_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate synthetic training data')
    parser.add_argument('--output_dir', type=str, default='/home/user/data/synthetic_text')
    parser.add_argument('--n_files', type=int, default=100)
    parser.add_argument('--lines_per_file', type=int, default=100)
    args = parser.parse_args()

    create_synthetic_data_files(args.output_dir, args.n_files, args.lines_per_file)
