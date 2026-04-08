#!/usr/bin/env python3
"""
Train GPT-2 with LSSAR attention on text data.
Supports both LSSAR and Softmax (baseline) models.
"""

import os
import sys
import math
import time
import json
import random
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
import numpy as np
from tqdm import tqdm

# Add method to path
sys.path.insert(0, str(Path(__file__).parent))

from gpt_lssar import create_model, MODEL_CONFIGS


def get_tokenizer():
    """Load GPT-2 tokenizer from local path."""
    local_path = '/home/user/data/tokenizer'
    if os.path.exists(local_path):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(local_path)
    else:
        from transformers import GPT2Tokenizer
        tok = GPT2Tokenizer.from_pretrained('gpt2')
    tok.pad_token = tok.eos_token
    return tok


class StreamingTokenizedDataset(IterableDataset):
    """Stream pre-tokenized sequences from a binary tensor file."""

    def __init__(self, tokens_path: str, seq_len: int, stride: int = None,
                 seed: int = 42, tokenizer=None):
        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.seed = seed
        self.tok = tokenizer or get_tokenizer()

        tokens_file = Path(tokens_path)
        if not tokens_file.exists():
            raise FileNotFoundError(f"Token file not found: {tokens_path}")

        self.tokens = torch.load(tokens_file)
        self.total_len = len(self.tokens)
        self.pos = 0
        self.rng = random.Random(seed)

    def __iter__(self):
        self.pos = self.rng.randint(0, self.stride - 1) % self.total_len
        count = 0
        while self.pos + self.seq_len <= self.total_len and count < 10000000:
            seq = self.tokens[self.pos:self.pos + self.seq_len]
            yield seq
            self.pos += self.stride
            count += 1
            if self.pos + self.seq_len > self.total_len:
                self.pos = self.rng.randint(0, self.stride - 1) % self.total_len

    @property
    def vocab_size(self):
        return self.tok.vocab_size


def get_data_loader(seq_len: int, batch_size: int, num_workers: int = 0,
                    tokens_path: str = None, seed: int = 42):
    """Create a data loader from pre-tokenized synthetic data."""
    if tokens_path is None:
        tokens_path = '/home/user/data/synthetic/all_tokens.pt'

    tok = get_tokenizer()
    dataset = StreamingTokenizedDataset(
        tokens_path=tokens_path,
        seq_len=seq_len,
        stride=seq_len,  # non-overlapping
        seed=seed,
        tokenizer=tok,
    )

    def collate(tokens_list):
        return torch.stack(tokens_list)

    loader = DataLoader(
        dataset, batch_size=batch_size,
        num_workers=num_workers, collate_fn=collate,
        pin_memory=True,
    )
    return loader, tok


def validate(model, val_loader, device, seq_len_eval=None):
    """Evaluate validation loss."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    n_batches = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating", leave=False):
            batch = batch.to(device)
            # Evaluate at different sequence lengths if specified
            if seq_len_eval and batch.shape[1] > seq_len_eval:
                # Evaluate on first seq_len_eval tokens
                batch = batch[:, :seq_len_eval]

            # Forward pass
            idx = batch[:, :-1]
            targets = batch[:, 1:]
            output = model(idx, targets)
            loss = output['loss']
            if loss is not None:
                total_loss += loss.item()
                total_tokens += 1
                n_batches += 1

    model.train()
    return total_loss / max(n_batches, 1)


def evaluate_at_lengths(model, val_data, tokenizer, device, lengths=[1024, 2048, 4096, 8192], max_batches=20):
    """Evaluate validation loss at multiple sequence lengths."""
    model.eval()
    results = {}

    for L in lengths:
        total_loss = 0.0
        count = 0

        with torch.no_grad():
            for batch in val_data:
                batch = batch.to(device)
                if batch.shape[1] < L:
                    # Pad or skip
                    if batch.shape[1] < 100:
                        continue
                    actual_len = min(L, batch.shape[1])
                    batch = batch[:, :actual_len]
                elif batch.shape[1] > L:
                    batch = batch[:, :L]

                idx = batch[:, :-1]
                targets = batch[:, 1:]
                try:
                    output = model(idx, targets)
                    if output['loss'] is not None:
                        total_loss += output['loss'].item()
                        count += 1
                except Exception as e:
                    print(f"  Error at length {L}: {e}")
                    break

                if count >= max_batches:
                    break

        if count > 0:
            results[L] = total_loss / count
        else:
            results[L] = float('nan')

    model.train()
    return results


def main():
    parser = argparse.ArgumentParser(description="Train GPT with LSSAR or Softmax attention")
    parser.add_argument('--model_type', type=str, default='lssar', choices=['lssar', 'softmax'])
    parser.add_argument('--model_size', type=str, default='gpt2', choices=['gpt2-s', 'gpt2', 'gpt2-xl'])
    parser.add_argument('--p', type=float, default=15.0, help='Power parameter for LSSAR sharpening')
    parser.add_argument('--tokens_path', type=str, default='/home/user/data/synthetic/all_tokens.pt',
                        help='Path to pre-tokenized token file')
    parser.add_argument('--seq_len', type=int, default=1024, help='Training sequence length')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--grad_accum', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--warmup_steps', type=int, default=100)
    parser.add_argument('--max_steps', type=int, default=2000)
    parser.add_argument('--eval_every', type=int, default=200)
    parser.add_argument('--save_every', type=int, default=500)
    parser.add_argument('--checkpoint_dir', type=str, default='/home/user/checkpoints')
    parser.add_argument('--output_dir', type=str, default='/home/user/output')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_sequences', type=int, default=10000, help='Number of sequences for synthetic data gen')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--gen_data', action='store_true', help='Generate synthetic data before training')
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    # Setup
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))

    # Seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"=" * 60)
    print(f"Training: {args.model_type} | Size: {args.model_size} | p={args.p}")
    print(f"Device: {device} | Seq Len: {args.seq_len} | Batch: {args.batch_size}")
    print(f"Data: {args.tokens_path}")
    print(f"=" * 60)

    # Create output directories
    out_dir = Path(args.output_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Get model config
    config = MODEL_CONFIGS[args.model_size]

    # Create model
    print(f"Creating {args.model_type} model...")
    model = create_model(
        model_type=args.model_type,
        p=args.p,
        vocab_size=50257,
        context_len=args.seq_len,
        n_layers=config['n_layers'],
        n_heads=config['n_heads'],
        d_model=config['d_model']
    )

    # Try to load pretrained GPT-2 weights for softmax baseline (optional)
    if args.model_type == 'softmax' and args.resume is None:
        print("Attempting to load pretrained GPT-2 weights for baseline...")
        try:
            local_model = '/home/user/data/gpt2_model'
            from transformers import GPT2Model
            if os.path.exists(local_model):
                pretrained = GPT2Model.from_pretrained(local_model)
            else:
                pretrained = GPT2Model.from_pretrained('gpt2')
            # Copy weights (note: positional embeddings won't match since we use RoPE)
            with torch.no_grad():
                for (name, param), (pt_name, pt_param) in zip(model.named_parameters(), pretrained.named_parameters()):
                    if param.shape == pt_param.shape:
                        param.copy_(pt_param)
            print("Loaded pretrained weights (partial)")
            del pretrained
        except Exception as e:
            print(f"Could not load pretrained weights: {e}")

    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    # Learning rate schedule (cosine decay)
    def lr_lambda(step):
        if step < args.warmup_steps:
            return step / args.warmup_steps
        progress = (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Data loaders
    # Optionally generate synthetic data inline
    tokens_path = args.tokens_path
    if (args.gen_data or not Path(tokens_path).exists()):
        print(f"Generating synthetic data (if not already present)...")
        try:
            from transformers import AutoTokenizer
            tok_path = '/home/user/data/tokenizer'
            if os.path.exists(tok_path):
                tok = AutoTokenizer.from_pretrained(tok_path)
            else:
                tok = AutoTokenizer.from_pretrained('gpt2')
            tok.pad_token = tok.eos_token
        except Exception as e:
            print(f"Could not load tokenizer: {e}")
            sys.exit(1)
        # Use small seed corpus for synthetic text generation
        _SG_CORPUS = "the quick brown fox jumps over the lazy dog and the cat runs in the garden the sun rises in the east and sets in the west with beautiful colors of orange and red a child plays in the park while birds sing on the trees and flowers bloom in spring the mountain stands tall with snow on its peak and rivers flow through the valley below the ocean waves crash against the rocks and the lighthouse shines bright through the night a scientist works in the laboratory studying the properties of matter and energy the artist paints a masterpiece on the canvas using vibrant colors and careful brushstrokes the musician plays a symphony in the concert hall while the audience listens in silence the chef prepares a delicious meal in the kitchen using fresh ingredients and spices the engineer designs a bridge across the river to connect two towns on opposite sides the doctor examines the patient in the hospital and prescribes medicine for the illness the teacher explains the lesson to the students who take notes and ask questions the farmer works in the field planting seeds and harvesting crops in the golden wheat the writer writes a story about adventure and mystery in a distant land across the sea the explorer travels to uncharted territories discovering new species and ancient ruins the philosopher thinks deeply about the meaning of life and the nature of reality itself the mathematician solves a complex equation that has puzzled scholars for centuries the astronomer observes the stars through the telescope studying galaxies far beyond our own the historian researches ancient civilizations examining artifacts and written records the architect designs a tall building with glass windows reflecting the clouds in the sky the dancer moves gracefully across the stage performing a beautiful ballet for the audience the poet writes verses about love and loss and the changing of the seasons through time the lawyer argues in the courtroom defending the rights of the client with evidence the pilot flies the airplane through the clouds landing safely at the destination airport the carpenter builds a wooden table in the workshop using tools and precision craftsmanship the gardener tends to the flowers removing weeds and watering the plants every morning the journalist writes an article about current events reporting facts and interviewing sources the psychologist helps patients understand their thoughts and feelings through conversation the biologist studies living organisms examining cells and genes under the microscope the geologist analyzes rock formations determining the age and history of the earth the economist studies the market trends predicting the future of the global economy the translator converts text from one language to another preserving the original meaning the photographer captures moments in time freezing images that tell stories without words the athlete trains hard every day improving strength and endurance for the competition the librarian organizes books on the shelves helping visitors find information they seek the courier delivers packages across the city navigating streets and traffic patterns the barber cuts hair giving customers a fresh look for job interviews and special occasions the baker wakes up early to prepare fresh bread and pastries for the morning customers the mechanic repairs the car engine fixing problems that keep vehicles running smoothly the plumber fixes leaky pipes installing new fixtures in bathrooms and kitchens the electrician wires the house installing outlets and switches for lights and appliances the florist arranges beautiful bouquets for weddings and birthdays and anniversaries the jeweler polishes precious gems setting them into rings and necklaces and bracelets the watchmaker repairs antique timepieces carefully adjusting gears and springs inside the tailor stitches custom clothing making alterations for a perfect fit every time the winemaker crushes grapes fermenting them into wine stored in barrels for aging the beekeeper tends to the hives collecting honey from flowers in the meadow nearby the shepherd guides the flock across the pasture protecting them from wolves and danger the sailor navigates by the stars steering the ship through storms on the open ocean the astronaut orbits the earth conducting experiments in the microgravity environment the referee enforces the rules of the game making calls that some agree and others dispute the trainer develops workout routines helping clients achieve fitness goals and health the recruiter screens candidates matching skills to job openings and company culture the auditor examines financial records ensuring accuracy and compliance with regulations the surveyor measures land plots creating maps for construction and property boundaries the translator interprets spoken language at international conferences facilitating dialogue the editor revises manuscripts correcting grammar and style for publication readiness the reviewer critiques films assessing cinematography and storytelling merit and impact the curator manages museum collections preserving artifacts for future generations the coder programs software applications writing functions and classes and algorithms the analyst interprets data building models to predict outcomes and inform decisions the strategist plans military operations coordinating forces and resources for victory the diplomat negotiates treaties between nations promoting peace and cooperation the mentor guides apprentices sharing wisdom and experience accumulated over years the volunteer serves the community helping those in need without expectation of reward the innovator creates new products solving problems with creative design and engineering the entrepreneur starts businesses taking risks investing capital for potential returns the regulator enforces rules protecting consumers and the environment and workers the campaigner advocates for causes raising awareness and mobilizing public support the inventor patents discoveries protecting intellectual property for commercial development the critic evaluates literature examining themes and narrative technique and language the navigator charts courses across oceans using maps and compasses and modern gps the planner designs cities organizing streets and districts and transportation networks the forecaster predicts weather patterns analyzing data to warn of storms and floods the inspector checks buildings ensuring safety standards are met for occupancy permits the classifier categorizes documents organizing information for retrieval and analysis the annotator labels data training machine learning models for pattern recognition the validator checks systems ensuring correct behavior under various conditions the monitor tracks metrics observing trends and anomalies in real time dashboards the investigator uncovers evidence reconstructing events through careful analysis the archivist preserves records maintaining archives for historical research access the modeler sculpts figures from clay and plaster creating statues and busts and reliefs the animator brings drawings to life frame by frame for film and television and games the conductor directs orchestras coordinating musicians for harmonious performances the composer writes music creating melodies and harmonies and arrangements the lyricist writes words for songs capturing emotions and stories in verses the vocalist sings melodies expressing feelings through tone and timing and phrasing the producer oversees recordings guiding artistic vision and technical execution the engineer mixes tracks balancing levels and frequencies for polished sound the dj creates sets blending tracks seamlessly for dance floors and parties and clubs the comedian tells jokes making audiences laugh with timing and observation and wit the storyteller captivates listeners weaving narratives with suspense and emotion the lecturer educates crowds presenting information with clarity and engagement the activist protests injustice rallying support for causes and demanding change the fundraiser solicits donations supporting charities and nonprofit organizations the social worker supports families providing counseling and resources and referrals the counselor offers therapy helping clients process trauma and develop coping skills the surgeon operates performing procedures to repair injuries and remove diseased tissue the dietitian plans nutrition creating meal plans for health and performance the trainer develops fitness programs building strength and endurance and flexibility the meditation calms the mind focusing on breath and presence and awareness the prayer speaks to the divine requesting guidance and blessings and protection the ecosystem sustains interdependent species and organisms maintaining balance the habitat provides shelter and food for species within specific environments the food chain transfers energy from plants through herbivores to carnivores and decomposers the energy pyramid shows energy decreasing at each trophic level from sun to apex predator the biodiversity hotspot maintains exceptional concentrations of endemic species the endangered species faces extinction requiring conservation and protection efforts the evolution shapes life over generations through natural selection and genetic drift the predator hunts prey controlling population sizes and removing weak individuals the scavenger consumes dead organisms recycling nutrients back into the ecosystem the producer synthesizes organic compounds through photosynthesis capturing solar energy the consumer eats other organisms transferring energy up the food chain the decomposer breaks down dead matter returning nutrients to soil and atmosphere"
        _sg_ngram = {}
        words = _SG_CORPUS.split()
        for i in range(len(words) - 3):
            key = tuple(words[i:i+3])
            nxt = words[i+3]
            if key not in _sg_ngram:
                _sg_ngram[key] = []
            _sg_ngram[key].append(nxt)
        n_sequences = args.num_sequences
        all_tokens = []
        for i in range(n_sequences):
            n_words = random.randint(8000, 10000)
            # FIXED: _sg_ngram keys are tuples; convert first key to list for mutation
            first_key = list(_sg_ngram.keys())[0]
            g_words = list(first_key)[:3]
            g_text = []
            for _ in range(n_words):
                key = tuple(g_words[-3:])
                if key in _sg_ngram:
                    nxt = random.choice(_sg_ngram[key])
                    g_words.append(nxt)
                    g_text.append(nxt)
                else:
                    fallback = list(random.choice(list(_sg_ngram.keys())))
                    g_words.extend(fallback)
            text = ' '.join(g_text)
            tokens = tok.encode(text, add_special_tokens=False)
            all_tokens.extend(tokens)
            if (i + 1) % 5000 == 0:
                print(f"  Generated {i+1}/{n_sequences} sequences, {len(all_tokens)/1e6:.1f}M tokens")
        tokens_tensor = torch.tensor(all_tokens, dtype=torch.long)
        Path(tokens_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(tokens_tensor, tokens_path)
        print(f"Saved {len(all_tokens)/1e6:.1f}M tokens to {tokens_path}")

    print(f"Loading data from {tokens_path}...")
    try:
        train_loader, tokenizer = get_data_loader(
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            tokens_path=tokens_path,
            seed=args.seed,
        )
        val_loader, _ = get_data_loader(
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            tokens_path=tokens_path,
            seed=args.seed + 1,
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        print("FATAL: Could not load data. Please generate synthetic data first.")
        sys.exit(1)

    print(f"Tokenizer: {type(tokenizer).__name__}")
    print(f"Train batches: {args.max_steps}")

    # Training loop
    model.train()
    step = 0
    total_tokens = 0
    train_start = time.time()

    pbar = tqdm(total=args.max_steps, desc=f"Train ({args.model_type})")
    val_loss_best = float('inf')

    # Training state for resuming
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        step = ckpt.get('step', 0)
        total_tokens = ckpt.get('total_tokens', 0)
        pbar.update(step)
        print(f"Resumed from step {step}")

    while step < args.max_steps:
        for batch in train_loader:
            if step >= args.max_steps:
                break

            batch = batch.to(device)

            # Forward pass
            idx = batch[:, :-1]
            targets = batch[:, 1:]
            output = model(idx, targets)
            loss = output['loss']

            if loss is None:
                continue

            # Backward pass
            loss = loss / args.grad_accum
            loss.backward()

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            step += 1
            batch_tokens = batch.numel()
            total_tokens += batch_tokens

            # Logging
            if step % 10 == 0:
                elapsed = time.time() - train_start
                tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0
                lr = scheduler.get_last_lr()[0]
                pbar.set_postfix({
                    'loss': f'{loss.item() * args.grad_accum:.4f}',
                    'lr': f'{lr:.2e}',
                    'tok/s': f'{tokens_per_sec:.0f}'
                })

            # Evaluation
            if step % args.eval_every == 0:
                pbar.write(f"\n--- Step {step}: Evaluating ---")
                val_loss = validate(model, val_loader, device)
                pbar.write(f"  Val loss @ train_len: {val_loss:.4f}")

                # Length extrapolation evaluation
                lengths = [args.seq_len, args.seq_len * 2, args.seq_len * 4, args.seq_len * 8]
                length_losses = evaluate_at_lengths(model, val_loader, tokenizer, device, lengths, max_batches=10)
                for L, l in length_losses.items():
                    pbar.write(f"  Val loss @ {L}: {l:.4f}")

                # Save best
                if val_loss < val_loss_best:
                    val_loss_best = val_loss
                    best_path = ckpt_dir / f'{args.model_type}_best.pt'
                    torch.save({
                        'model': model.state_dict(),
                        'step': step,
                        'val_loss': val_loss,
                        'args': vars(args),
                    }, best_path)
                    pbar.write(f"  Saved best model: {best_path}")

                model.train()

            # Checkpointing
            if step % args.save_every == 0:
                ckpt_path = ckpt_dir / f'{args.model_type}_step{step}.pt'
                torch.save({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'step': step,
                    'total_tokens': total_tokens,
                    'args': vars(args),
                }, ckpt_path)
                pbar.write(f"  Checkpoint: {ckpt_path}")

            pbar.update(1)

            if step >= args.max_steps:
                break

    pbar.close()

    # Final evaluation
    print("\n--- Final Evaluation ---")
    val_loss = validate(model, val_loader, device)
    print(f"Final val loss @ train_len: {val_loss:.4f}")

    lengths = [args.seq_len, args.seq_len * 2, args.seq_len * 4, args.seq_len * 8]
    length_losses = evaluate_at_lengths(model, val_loader, tokenizer, device, lengths, max_batches=30)

    print("\nLength Extrapolation Results:")
    for L, l in length_losses.items():
        print(f"  Seq {L}: {l:.4f}")

    # Save final results
    results = {
        'model_type': args.model_type,
        'model_size': args.model_size,
        'p': args.p,
        'steps': step,
        'total_tokens': total_tokens,
        'final_val_loss': val_loss,
        'length_extrapolation': {str(k): v for k, v in length_losses.items()},
        'args': vars(args),
    }

    results_path = out_dir / f'{args.model_type}_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
