#!/bin/bash
# Job script: Generate synthetic data + Train LSSAR + Evaluate
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access

set -e

cd /home/user

mkdir -p /home/user/logs /home/user/checkpoints /home/user/scoring

echo "=== GPU Info ==="
python3 -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Devices:', torch.cuda.device_count()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')" 2>&1

echo ""
echo "=== Environment ==="
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import tokenizers; print('tokenizers:', tokenizers.__version__)"
python3 -c "import numpy; print('numpy:', numpy.__version__)"

echo ""
echo "=== Step 1: Generate Synthetic Data ==="
mkdir -p /home/user/data/synthetic
python3 << 'PYEOF'
import os, sys, torch, random
from pathlib import Path
from transformers import AutoTokenizer

tok_path = '/home/user/data/tokenizer'
tok = AutoTokenizer.from_pretrained(tok_path) if os.path.exists(tok_path) else AutoTokenizer.from_pretrained('gpt2')
tok.pad_token = tok.eos_token
print(f'Tokenizer: {type(tok).__name__}')

_SG_CORPUS = '''the quick brown fox jumps over the lazy dog and the cat runs in the garden the sun rises in the east and sets in the west with beautiful colors of orange and red a child plays in the park while birds sing on the trees and flowers bloom in spring the mountain stands tall with snow on its peak and rivers flow through the valley below the ocean waves crash against the rocks and the lighthouse shines bright through the night a scientist works in the laboratory studying the properties of matter and energy the artist paints a masterpiece on the canvas using vibrant colors and careful brushstrokes the musician plays a symphony in the concert hall while the audience listens in silence the chef prepares a delicious meal in the kitchen using fresh ingredients and spices the engineer designs a bridge across the river to connect two towns on opposite sides the doctor examines the patient in the hospital and prescribes medicine for the illness the teacher explains the lesson to the students who take notes and ask questions the farmer works in the field planting seeds and harvesting crops in the golden wheat the writer writes a story about adventure and mystery in a distant land across the sea the explorer travels to uncharted territories discovering new species and ancient ruins the philosopher thinks deeply about the meaning of life and the nature of reality itself the mathematician solves a complex equation that has puzzled scholars for centuries the astronomer observes the stars through the telescope studying galaxies far beyond our own the historian researches ancient civilizations examining artifacts and written records the architect designs a tall building with glass windows reflecting the clouds in the sky the dancer moves gracefully across the stage performing a beautiful ballet for the audience the poet writes verses about love and loss and the changing of the seasons through time the lawyer argues in the courtroom defending the rights of the client with evidence the pilot flies the airplane through the clouds landing safely at the destination airport the carpenter builds a wooden table in the workshop using tools and precision craftsmanship the gardener tends to the flowers removing weeds and watering the plants every morning the journalist writes an article about current events reporting facts and interviewing sources the psychologist helps patients understand their thoughts and feelings through conversation the biologist studies living organisms examining cells and genes under the microscope the geologist analyzes rock formations determining the age and history of the earth the economist studies the market trends predicting the future of the global economy the translator converts text from one language to another preserving the original meaning the photographer captures moments in time freezing images that tell stories without words the athlete trains hard every day improving strength and endurance for the competition the librarian organizes books on the shelves helping visitors find information they seek the courier delivers packages across the city navigating streets and traffic patterns the barber cuts hair giving customers a fresh look for job interviews and special occasions the baker wakes up early to prepare fresh bread and pastries for the morning customers the mechanic repairs the car engine fixing problems that keep vehicles running smoothly the plumber fixes leaky pipes installing new fixtures in bathrooms and kitchens the electrician wires the house installing outlets and switches for lights and appliances the florist arranges beautiful bouquets for weddings and birthdays and anniversaries the jeweler polishes precious gems setting them into rings and necklaces and bracelets the watchmaker repairs antique timepieces carefully adjusting gears and springs inside the tailor stitches custom clothing making alterations for a perfect fit every time the winemaker crushes grapes fermenting them into wine stored in barrels for aging the beekeeper tends to the hives collecting honey from flowers in the meadow nearby the shepherd guides the flock across the pasture protecting them from wolves and danger the sailor navigates by the stars steering the ship through storms on the open ocean the astronaut orbits the earth conducting experiments in the microgravity environment the referee enforces the rules of the game making calls that some agree and others dispute the trainer develops workout routines helping clients achieve fitness goals and health the recruiter screens candidates matching skills to job openings and company culture the auditor examines financial records ensuring accuracy and compliance with regulations the surveyor measures land plots creating maps for construction and property boundaries the translator interprets spoken language at international conferences facilitating dialogue the editor revises manuscripts correcting grammar and style for publication readiness the reviewer critiques films assessing cinematography and storytelling merit and impact the curator manages museum collections preserving artifacts for future generations the coder programs software applications writing functions and classes and algorithms the analyst interprets data building models to predict outcomes and inform decisions the strategist plans military operations coordinating forces and resources for victory the diplomat negotiates treaties between nations promoting peace and cooperation the mentor guides apprentices sharing wisdom and experience accumulated over years the volunteer serves the community helping those in need without expectation of reward the innovator creates new products solving problems with creative design and engineering the entrepreneur starts businesses taking risks investing capital for potential returns the regulator enforces rules protecting consumers and the environment and workers the campaigner advocates for causes raising awareness and mobilizing public support the inventor patents discoveries protecting intellectual property for commercial development the critic evaluates literature examining themes and narrative technique and language the navigator charts courses across oceans using maps and compasses and modern gps the planner designs cities organizing streets and districts and transportation networks the forecaster predicts weather patterns analyzing data to warn of storms and floods the inspector checks buildings ensuring safety standards are met for occupancy permits the classifier categorizes documents organizing information for retrieval and analysis the annotator labels data training machine learning models for pattern recognition the validator checks systems ensuring correct behavior under various conditions the monitor tracks metrics observing trends and anomalies in real time dashboards the investigator uncovers evidence reconstructing events through careful analysis the archivist preserves records maintaining archives for historical research access'''

_sg_ngram = {}
words = _SG_CORPUS.split()
for i in range(len(words) - 3):
    key = tuple(words[i:i+3])
    nxt = words[i+3]
    if key not in _sg_ngram:
        _sg_ngram[key] = []
    _sg_ngram[key].append(nxt)
print(f'N-gram model: {len(_sg_ngram)} keys')

n_sequences = 2000
all_tokens = []
for i in range(n_sequences):
    n_words = random.randint(8000, 10000)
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
    if (i + 1) % 500 == 0:
        print(f'  Generated {i+1}/{n_sequences} sequences, {len(all_tokens)/1e6:.1f}M tokens')

tokens_tensor = torch.tensor(all_tokens, dtype=torch.long)
output_path = '/home/user/data/synthetic/all_tokens.pt'
torch.save(tokens_tensor, output_path)
print(f'Saved {len(all_tokens)/1e6:.1f}M tokens to {output_path}')
PYEOF

echo ""
echo "=== Step 2: Train LSSAR Model ==="
LSSAR_CKPT_DIR="/home/user/checkpoints/lssar_gpt2_s"
mkdir -p "$LSSAR_CKPT_DIR"

python3 -m method.train \
    --model_type="lssar" \
    --model_size="gpt2-s" \
    --p=15.0 \
    --seq_len=1024 \
    --batch_size=8 \
    --max_steps=1000 \
    --eval_every=200 \
    --save_every=500 \
    --lr=1e-4 \
    --warmup_steps=50 \
    --seed=42 \
    --tokens_path=/home/user/data/synthetic/all_tokens.pt \
    --checkpoint_dir="$LSSAR_CKPT_DIR" \
    --output_dir="$LSSAR_CKPT_DIR" \
    2>&1 | tee "$LSSAR_CKPT_DIR/train.log"

LSSAR_BEST=$(ls -t "$LSSAR_CKPT_DIR"/*_best.pt 2>/dev/null | head -1 || ls -t "$LSSAR_CKPT_DIR"/*.pt 2>/dev/null | head -1)
echo "LSSAR best checkpoint: $LSSAR_BEST"

echo ""
echo "=== Step 3: Train Softmax Baseline ==="
SOFTMAX_CKPT_DIR="/home/user/checkpoints/softmax_gpt2_s"
mkdir -p "$SOFTMAX_CKPT_DIR"

python3 -m method.train \
    --model_type="softmax" \
    --model_size="gpt2-s" \
    --seq_len=1024 \
    --batch_size=8 \
    --max_steps=1000 \
    --eval_every=200 \
    --save_every=500 \
    --lr=1e-4 \
    --warmup_steps=50 \
    --seed=42 \
    --tokens_path=/home/user/data/synthetic/all_tokens.pt \
    --checkpoint_dir="$SOFTMAX_CKPT_DIR" \
    --output_dir="$SOFTMAX_CKPT_DIR" \
    2>&1 | tee "$SOFTMAX_CKPT_DIR/train.log"

SOFTMAX_BEST=$(ls -t "$SOFTMAX_CKPT_DIR"/*_best.pt 2>/dev/null | head -1 || ls -t "$SOFTMAX_CKPT_DIR"/*.pt 2>/dev/null | head -1)
echo "Softmax best checkpoint: $SOFTMAX_BEST"

echo ""
echo "=== Step 4: Evaluate Models ==="

python3 -c "
import sys
sys.path.insert(0, '/home/user')
from eval.evaluate_model import evaluate_model
import json
import os

scores = {'length_extrapolation': {'results': {}}, 'passkey_retrieval': {'results': {}}}

# Evaluate LSSAR
if '$LSSAR_BEST' and os.path.exists('$LSSAR_BEST'):
    print('Evaluating LSSAR...')
    r = evaluate_model('$LSSAR_BEST', model_type='lssar', model_size='gpt2-s', p=15.0, seq_len=1024, n_passkey_trials=100)
    if 'length_extrapolation' in r:
        scores['length_extrapolation']['results']['lssar_p15'] = r['length_extrapolation']
    if 'passkey_retrieval' in r:
        scores['passkey_retrieval']['results']['lssar_p15'] = r['passkey_retrieval']
    print('LSSAR results:', json.dumps(r, indent=2))

# Evaluate Softmax
if '$SOFTMAX_BEST' and os.path.exists('$SOFTMAX_BEST'):
    print('Evaluating Softmax...')
    r = evaluate_model('$SOFTMAX_BEST', model_type='softmax', model_size='gpt2-s', p=15.0, seq_len=1024, n_passkey_trials=100)
    if 'length_extrapolation' in r:
        scores['length_extrapolation']['results']['softmax'] = r['length_extrapolation']
    if 'passkey_retrieval' in r:
        scores['passkey_retrieval']['results']['softmax'] = r['passkey_retrieval']
    print('Softmax results:', json.dumps(r, indent=2))

with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Scores written to /home/user/scoring/scores.json')
" 2>&1 | tee /home/user/logs/evaluation.log

echo ""
echo "=== All Complete ==="
cat /home/user/scoring/scores.json
