#!/usr/bin/env python3
"""
Generate synthetic pre-tokenized dataset for LSSAR training.
Uses n-gram language model to generate diverse, long-form text.
Saves tokenized sequences as binary files for efficient streaming.
"""
import os
import sys
import json
import random
import pickle
from pathlib import Path

import torch
from transformers import AutoTokenizer

# ── Corpus seed ──────────────────────────────────────────────────────────────
_CORPUS = """
the quick brown fox jumps over the lazy dog and the cat runs in the garden
the sun rises in the east and sets in the west with beautiful colors of orange and red
a child plays in the park while birds sing on the trees and flowers bloom in spring
the mountain stands tall with snow on its peak and rivers flow through the valley below
the ocean waves crash against the rocks and the lighthouse shines bright through the night
a scientist works in the laboratory studying the properties of matter and energy
the artist paints a masterpiece on the canvas using vibrant colors and careful brushstrokes
the musician plays a symphony in the concert hall while the audience listens in silence
the chef prepares a delicious meal in the kitchen using fresh ingredients and spices
the engineer designs a bridge across the river to connect two towns on opposite sides
the doctor examines the patient in the hospital and prescribes medicine for the illness
the teacher explains the lesson to the students who take notes and ask questions
the farmer works in the field planting seeds and harvesting crops in the golden wheat
the writer writes a story about adventure and mystery in a distant land across the sea
the explorer travels to uncharted territories discovering new species and ancient ruins
the philosopher thinks deeply about the meaning of life and the nature of reality itself
the mathematician solves a complex equation that has puzzled scholars for centuries
the astronomer observes the stars through the telescope studying galaxies far beyond our own
the historian researches ancient civilizations examining artifacts and written records
the architect designs a tall building with glass windows reflecting the clouds in the sky
the dancer moves gracefully across the stage performing a beautiful ballet for the audience
the poet writes verses about love and loss and the changing of the seasons through time
the lawyer argues in the courtroom defending the rights of the client with evidence
the pilot flies the airplane through the clouds landing safely at the destination airport
the carpenter builds a wooden table in the workshop using tools and precision craftsmanship
the gardener tends to the flowers removing weeds and watering the plants every morning
the journalist writes an article about current events reporting facts and interviewing sources
the psychologist helps patients understand their thoughts and feelings through conversation
the biologist studies living organisms examining cells and genes under the microscope
the geologist analyzes rock formations determining the age and history of the earth
the economist studies the market trends predicting the future of the global economy
the translator converts text from one language to another preserving the original meaning
the photographer captures moments in time freezing images that tell stories without words
the athlete trains hard every day improving strength and endurance for the competition
the librarian organizes books on the shelves helping visitors find information they seek
the courier delivers packages across the city navigating streets and traffic patterns
the barber cuts hair giving customers a fresh look for job interviews and special occasions
the baker wakes up early to prepare fresh bread and pastries for the morning customers
the mechanic repairs the car engine fixing problems that keep vehicles running smoothly
the plumber fixes leaky pipes installing new fixtures in bathrooms and kitchens
the electrician wires the house installing outlets and switches for lights and appliances
the florist arranges beautiful bouquets for weddings and birthdays and anniversaries
the jeweler polishes precious gems setting them into rings and necklaces and bracelets
the watchmaker repairs antique timepieces carefully adjusting gears and springs inside
the tailor stitches custom clothing making alterations for a perfect fit every time
the winemaker crushes grapes fermenting them into wine stored in barrels for aging
the beekeeper tends to the hives collecting honey from flowers in the meadow nearby
the shepherd guides the flock across the pasture protecting them from wolves and danger
the sailor navigates by the stars steering the ship through storms on the open ocean
the astronaut orbits the earth conducting experiments in the microgravity environment
the referee enforces the rules of the game making calls that some agree and others dispute
the trainer develops workout routines helping clients achieve fitness goals and health
the recruiter screens candidates matching skills to job openings and company culture
the auditor examines financial records ensuring accuracy and compliance with regulations
the surveyor measures land plots creating maps for construction and property boundaries
the translator interprets spoken language at international conferences facilitating dialogue
the editor revises manuscripts correcting grammar and style for publication readiness
the reviewer critiques films assessing cinematography and storytelling merit and impact
the curator manages museum collections preserving artifacts for future generations
the translator deciphers ancient texts decoding languages lost to history for scholarship
the coder programs software applications writing functions and classes and algorithms
the analyst interprets data building models to predict outcomes and inform decisions
the strategist plans military operations coordinating forces and resources for victory
the diplomat negotiates treaties between nations promoting peace and cooperation
the mentor guides apprentices sharing wisdom and experience accumulated over years
the volunteer serves the community helping those in need without expectation of reward
the mediator resolves conflicts between parties finding common ground and compromise
the innovator creates new products solving problems with creative design and engineering
the entrepreneur starts businesses taking risks investing capital for potential returns
the regulator enforces rules protecting consumers and the environment and workers
the campaigner advocates for causes raising awareness and mobilizing public support
the inventor patents discoveries protecting intellectual property for commercial development
the critic evaluates literature examining themes and narrative technique and language
the mentor coaches sports teams teaching skills and strategy and teamwork and discipline
the trainer exercises horses breaking them for riding and competition and show events
the warden manages the prison maintaining order and security for staff and inmates
the navigator charts courses across oceans using maps and compasses and modern gps
the surveyor measures buildings determining dimensions for construction and renovation
the surveyor maps terrain creating topographic representations for engineering projects
the planner designs cities organizing streets and districts and transportation networks
the forecaster predicts weather patterns analyzing data to warn of storms and floods
the inspector checks buildings ensuring safety standards are met for occupancy permits
the surveyor certifies documents verifying accuracy of measurements and legal boundaries
the trainer evaluates athletes measuring performance and progress over time and seasons
the examiner designs tests assessing knowledge and skills and competencies and abilities
the evaluator rates proposals scoring them against criteria for funding decisions
the classifier categorizes documents organizing information for retrieval and analysis
the annotator labels data training machine learning models for pattern recognition
the validator checks systems ensuring correct behavior under various conditions
the monitor tracks metrics observing trends and anomalies in real time dashboards
the auditor traces transactions following the money through complex financial systems
the investigator uncovers evidence reconstructing events through careful analysis
the archivist preserves records maintaining archives for historical research access
the conservator restores paintings cleaning and repairing damage from age and neglect
the engraver carves text into metal plates for printing books and documents and maps
the typographer designs fonts choosing letterforms and spacing for readability and style
the calligrapher writes beautiful script using pen and ink on parchment and paper
the illuminator decorates manuscripts with gold leaf and vibrant pigments and designs
the weaver creates fabric threads interlacing them on looms into patterns and textures
the potter shapes clay on wheels firing it in kilns to create vessels and dishes
the smith forges metal heating and hammering it into tools and weapons and structures
the glazier installs windows fitting glass panes into frames for buildings and homes
the thatcher roofs cottages using straw and reeds providing insulation from weather
the cooper makes barrels staves and hoops shaping wood for storing wine and beer
the miller grinds grain into flour powering windmills and waterwheels for villages
the tanner cures leather hides preparing them for shoes and belts and bags and cases
the fuller cleans cloth removing oils and dirt with water and urine and fuller's earth
the dyer colors fabric soaking it in vats of pigment and mordant for permanence
the printer sets type arranging letters and images for presses and paper and books
the binder assembles books stitching signatures and covering them with leather and cloth
the gilder applies gold leaf to frames and statues and religious icons and altarpieces
the enameler fires powdered glass onto metal creating colorful designs and jewelry
the lapidary cuts and polishes gemstones for jewelry and decorative purposes
the glassblower shapes molten glass blowing and molding it into vessels and ornaments
the marquetry crafts decorative surfaces inlaying wood veneers into geometric patterns
the parquetry creates flooring patterns arranging wood pieces in herringbone and chevron
the intarsia produces mosaic images using wood inlays of different colors and species
the scrimshaw etches designs onto whale bone and ivory with needles and ink
the origami folds paper into cranes and animals and geometric shapes and figures
the kite maker constructs kites using bamboo and silk and paper for flying in wind
the instrument maker builds violins and guitars using wood and varnish and catgut
the bowyer crafts bows from yew wood for archery and hunting and sport shooting
the fletcher makes arrows with feathered fletching and sharpened points and nocks
the armorer forges swords and shields and chainmail protecting knights in battle
the siege engineer designs catapults and trebuchets for breaking castle walls
the clockmaker assembles timepieces with gears and springs and pendulums and hands
the compass makeragnetizes needles floating in water for navigation and direction
the lens grinder polishes glass curves for spectacles and telescopes and microscopes
the instrument maker calibrates gauges and meters measuring temperature and pressure
the modeler sculpts figures from clay and plaster creating statues and busts and reliefs
the animator brings drawings to life frame by frame for film and television and games
the puppeteer manipulates puppets telling stories through movement and voice and music
the ventriloquist throws voice to dummies creating the illusion of speaking figures
the acrobat performs tumbling and balancing feats demonstrating flexibility and strength
the juggler keeps multiple objects in motion practicing coordination and timing and focus
the magician performs illusions using sleight of hand and misdirection and props
the escape artist breaks free from restraints demonstrating flexibility and cunning
the fire-eater manipulates flame safely swallowing and breathing fire for audiences
the strongman lifts heavy weights demonstrating extraordinary power and endurance
the marksman shoots accurately at targets demonstrating precision and control
the trainer domasticates animals teaching them tricks and behaviors for performance
the handler trains service dogs assisting people with disabilities and special needs
the breeder raises livestock improving genetics through careful selection and breeding
the farrier shoes horses trimming hooves and fitting metal shoes for protection
the huntsman tracks game following trails through forests and fields and mountains
the fisherman casts nets and lines catching fish from rivers and lakes and oceans
the diver explores underwater environments collecting specimens and repairing structures
the salvager recovers sunken treasures from shipwrecks on the ocean floor
the lifeguard watches swimmers preventing drowning and administering first aid
the ranger patrols wilderness areas protecting wildlife and enforcing park rules
the guide leads tourists through museums and landmarks sharing historical context
the concierge assists hotel guests with reservations and recommendations and services
the usher guides theater patrons to their seats for performances and shows and events
the steward serves passengers on aircraft providing food and safety instructions
the conductor directs orchestras coordinating musicians for harmonious performances
the soloist plays featured parts performing virtuosic passages with skill and emotion
the accompanist supports singers and instrumentalists providing harmonic foundation
the composer writes music creating melodies and harmonies and arrangements
the arranger adapts music for different ensembles and instruments and styles
the lyricist writes words for songs capturing emotions and stories in verses
the vocalist sings melodies expressing feelings through tone and timing and phrasing
the instrumentalist plays instruments producing sounds through technique and expression
the percussionist maintains rhythm using drums and cymbals and mallets and sticks
the bassist provides low-end foundation supporting harmonies and driving beats
the guitarist plays chords and melodies using acoustic and electric instruments
the keyboardist covers multiple parts arranging harmonies and melodies simultaneously
the producer oversees recordings guiding artistic vision and technical execution
the engineer mixes tracks balancing levels and frequencies for polished sound
the mastering engineer optimizes final audio preparing it for distribution and release
the dj creates sets blending tracks seamlessly for dance floors and parties and clubs
the mc drives energy on stage hyping crowds and introducing performers and artists
the poet performs spoken word reciting verses with passion and rhythm and cadence
the comedian tells jokes making audiences laugh with timing and observation and wit
the storyteller captivates listeners weaving narratives with suspense and emotion
the lecturer educates crowds presenting information with clarity and engagement
the preacher delivers sermons inspiring congregations with messages of faith and hope
the activist protests injustice rallying support for causes and demanding change
the fundraiser solicits donations supporting charities and nonprofit organizations
the advocate pleads for clients defending rights and interests in legal proceedings
the negotiator bargains for positions finding compromises and mutual agreements
the mediator facilitates resolution guiding opposing parties toward settlement
the arbiter decides disputes making binding judgments based on evidence and rules
the umpire calls balls and strikes officiating games and enforcing regulations
the judge presides over trials ensuring fair proceedings and just outcomes
the magistrate issues warrants authorizing searches and arrests and seizures
the clerk records proceedings transcribing testimony and maintaining official records
the bailiff maintains courtroom order escorting prisoners and enforcing directives
the warden oversees prisons managing populations and rehabilitation programs
the probation officer monitors offenders supervising compliance with court orders
the social worker supports families providing counseling and resources and referrals
the counselor offers therapy helping clients process trauma and develop coping skills
the psychiatrist prescribes medication treating mental health conditions and disorders
the nurse assists physicians providing patient care and administering treatments
the pharmacist dispenses prescriptions verifying dosages and checking interactions
the paramedic responds to emergencies providing critical care and transportation
the surgeon operates performing procedures to repair injuries and remove diseased tissue
the dentist repairs teeth performing cleanings and fillings and extractions
the optometrist tests vision prescribing lenses and detecting eye diseases early
the audiologist treats hearing loss fitting devices and providing rehabilitation
the physical therapist rehabilitates injuries restoring mobility and function
the occupational therapist helps patients regain daily living and working skills
the speech therapist treats communication disorders improving speech and language
the dietitian plans nutrition creating meal plans for health and performance
the nutritionist advises on diet promoting wellness and preventing disease
the trainer develops fitness programs building strength and endurance and flexibility
the masseur provides therapeutic massage relieving muscle tension and pain
the acupuncturist treats pain inserting needles at specific points on the body
the herbalist prescribes plant remedies using traditional knowledge and preparations
the homeopath administers diluted remedies stimulating self-healing mechanisms
the faith healer provides spiritual healing through prayer and rituals and belief
the medium connects with spirits receiving messages from those who have passed
the fortune teller predicts future events using cards and crystals and stars
the astrologer interprets celestial positions advising on personality and destiny
the numerologist analyzes numbers finding significance in dates and names and patterns
the graphologist examines handwriting assessing personality and character traits
the physiognomist judges character by facial features and expressions and structure
the palmist reads lines on hands predicting life events and personal attributes
the cartomancer casts tarot cards providing guidance and insight and reflection
the runesmith carves runes consulting ancient symbols for answers and direction
the scryer gazes into crystals perceiving visions and messages from other realms
the dowser uses rods to locate water sources and buried objects underground
the diviner predicts outcomes using various methods and traditions and practices
the prophet speaks divine revelation foretelling events and delivering warnings
the oracle provides cryptic answers to questions about the future and destiny
the sage offers wisdom accumulated through years of study and contemplation
the elder shares knowledge passed down through generations of experience
the keeper guards secrets protecting information and artifacts of importance
the guardian watches over places ensuring safety and security and preservation
the sentinel patrols boundaries alerting others to threats and dangers approaching
the watchdog monitors situations reporting developments and changes and anomalies
the guardian angel protects individuals guiding them away from harm and danger
the spirit animal guides through life offering strengths and protection and wisdom
the totem pole represents tribal identity and ancestry and spiritual beliefs
the shrine honors ancestors and deities providing a place for worship and offerings
the altar serves as sacred space for rituals and prayers and ceremonies
the ritual marks transitions marking births and deaths and marriages and seasons
the ceremony celebrates occasions honoring achievements and milestones and unions
the festival gathers communities for feasting and dancing and music and joy
the pilgrimage journeys to sacred sites seeking spiritual growth and enlightenment
the retreat withdraws from distractions pursuing meditation and reflection and peace
the vigil keeps watch through the night observing stars and waiting for dawn
the meditation calms the mind focusing on breath and presence and awareness
the prayer speaks to the divine requesting guidance and blessings and protection
the chant repeats sacred sounds raising vibrations and invoking spiritual presence
the hymn praises through song expressing devotion and reverence and gratitude
the psalm recounts stories of faith celebrating divine goodness and mercy
the mantra repeats sacred syllables focusing the mind and transcending ego
the sutra recites teachings preserving wisdom in concise and memorable form
the tantra explores sacred energy channels and chakras and Kundalini awakening
the koan poses unanswerable questions transcending rational thought and duality
the parable illustrates spiritual truths through simple stories and metaphors
the fable teaches moral lessons through animal characters and their actions
the allegory represents abstract ideas through symbolic characters and events
the myth explains origins of gods and heroes and natural phenomena and customs
the legend recounts heroic deeds of famous figures from history and tradition
the saga chronicles epic adventures spanning generations of families and nations
the epic celebrates heroic journeys overcoming impossible odds and monsters and trials
the odyssey describes a long difficult journey homeward full of trials and wonders
the quest pursues a sacred object or goal requiring courage and sacrifice and wisdom
the pilgrimage seeks spiritual enlightenment traveling to holy sites and teachers
the voyage explores unknown territories discovering new lands and peoples and ideas
the expedition investigates scientific questions gathering data and specimens and observations
the mission accomplishes specific objectives deploying resources and personnel and time
the campaign coordinates strategic efforts across multiple battles and theaters
the operation executes tactical plans combining forces and assets and timelines
the project develops products managing tasks and resources and milestones and risks
the program implements policies allocating funding and personnel and oversight
the system integrates components working together to achieve complex objectives
the network connects nodes facilitating communication and coordination and trade
the platform enables transactions supporting exchanges and interactions and services
the marketplace brings buyers and sellers together for commerce and economic activity
the ecosystem sustains interdependent species and organisms maintaining balance
the biome contains characteristic flora and fauna adapted to climate and geography
the habitat provides shelter and food for species within specific environments
the niche defines the role each species plays in the ecological community
the food chain transfers energy from plants through herbivores to carnivores and decomposers
the water cycle evaporates and condenses and precipitates and flows and transpires
the carbon cycle exchanges carbon between atmosphere and oceans and organisms
the nitrogen cycle converts nitrogen through atmosphere and soil and plants and animals
the phosphorus cycle weathers rocks releasing phosphorus absorbed by plants and animals
the sulfur cycle oxidizes and reduces sulfur through geological and biological processes
the energy pyramid shows energy decreasing at each trophic level from sun to apex predator
the biodiversity hotspot maintains exceptional concentrations of endemic species
the keystone species influences ecosystem structure disproportionately to its abundance
the invasive species displaces natives disrupting established ecological relationships
the endangered species faces extinction requiring conservation and protection efforts
the extinct species has disappeared from earth leaving fossils and genetic traces
the living fossil survives from ancient times relatively unchanged like the coelacanth
the hybrid combines traits of two species sometimes creating new varieties and forms
the mutation introduces genetic variation potentially conferring advantage or disadvantage
the adaptation evolves traits improving survival and reproduction in specific environments
the speciation divides populations into separate species through reproductive isolation
the evolution shapes life over generations through natural selection and genetic drift
the extinction ends lineages clearing ecological niches for new forms of life to fill
the radiation diversifies species colonizing new habitats and exploiting new resources
the convergence evolves similar traits independently in unrelated lineages adapting to similar niches
the coevolution adapts species reciprocally as predators and prey and hosts and symbionts evolve together
the symbiosis houses different species living together in intimate relationships
the mutualism benefits both species involved like bees pollinating flowers
the commensalism benefits one species without affecting the other like barnacles on whales
the parasitism benefits the parasite while harming the host like ticks feeding on blood
the predator hunts prey controlling population sizes and removing weak individuals
the scavenger consumes dead organisms recycling nutrients back into the ecosystem
the decomposer breaks down dead matter returning nutrients to soil and atmosphere
the producer synthesizes organic compounds through photosynthesis capturing solar energy
the consumer eats other organisms transferring energy up the food chain
the detritivore consumes detritus fragments accelerating decomposition and nutrient cycling
""".strip()


def build_ngram(corpus: str, n: int = 3):
    """Build n-gram transition model from corpus text."""
    words = corpus.split()
    model = {}
    for i in range(len(words) - n):
        key = tuple(words[i:i+n])
        nxt = words[i+n]
        if key not in model:
            model[key] = []
        model[key].append(nxt)
    return model


def gen_text(ngram_model, max_words: int = 2000):
    """Generate text using n-gram model."""
    words = list(ngram_model.keys())[0][:3] if ngram_model else ['the']
    for _ in range(max_words):
        key = tuple(words[-3:])
        if key in ngram_model:
            nxt = random.choice(ngram_model[key])
            words.append(nxt)
        else:
            # Random restart
            words.extend(list(random.choice(list(ngram_model.keys()))))
    return ' '.join(words)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='/home/user/data/synthetic')
    parser.add_argument('--num_sequences', type=int, default=50000)
    parser.add_argument('--min_words', type=int, default=8000)
    parser.add_argument('--max_words', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tokenizer_path', type=str, default='/home/user/data/downloads/tokenizer')
    args = parser.parse_args()

    random.seed(args.seed)
    print(f"Building n-gram model...")
    ngram = build_ngram(_CORPUS, n=3)
    print(f"  {len(ngram)} unique trigram keys")

    print(f"Loading tokenizer from {args.tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    tokenizer.pad_token = tokenizer.eos_token
    print(f"  Vocab size: {tokenizer.vocab_size}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.num_sequences} sequences...")
    all_tokens = []
    for i in range(args.num_sequences):
        n_words = random.randint(args.min_words, args.max_words)
        text = gen_text(ngram, max_words=n_words)
        tokens = tokenizer.encode(text, add_special_tokens=False)
        all_tokens.extend(tokens)

        if (i + 1) % 1000 == 0:
            print(f"  Generated {i+1}/{args.num_sequences} sequences, "
                  f"{len(all_tokens)/1e6:.1f}M tokens so far")

    print(f"Total tokens: {len(all_tokens)/1e6:.1f}M")

    # Save as binary tensor for efficient loading
    tokens_tensor = torch.tensor(all_tokens, dtype=torch.long)
    torch.save(tokens_tensor, out_dir / 'all_tokens.pt')
    print(f"Saved tokenized corpus to {out_dir / 'all_tokens.pt'}")

    # Also save metadata
    metadata = {
        'num_sequences': args.num_sequences,
        'total_tokens': len(all_tokens),
        'min_words': args.min_words,
        'max_words': args.max_words,
        'seed': args.seed,
        'vocab_size': tokenizer.vocab_size,
    }
    with open(out_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {out_dir / 'metadata.json'}")


if __name__ == '__main__':
    main()
