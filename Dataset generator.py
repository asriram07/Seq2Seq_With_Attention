"""
Synthetic multi-category trivia QA dataset generator.

Goal: produce (question, answer) pairs that are simple enough for a small
"from-scratch" LSTM+attention model to actually learn, while still being
structured like real question-answering (entity-in-question -> fact-as-answer).

Each category has:
  - a list of templates (question patterns with a {entity} slot)
  - a list of (entity, answer) facts

We generate examples by plugging facts into templates. Multiple templates per
category give phrasing variety without blowing up vocabulary.
"""

import json
import random
from pathlib import Path

random.seed(42)

# ---------------------------------------------------------------------------
# 1. Categories: templates + facts
# ---------------------------------------------------------------------------

CATEGORIES = {

    "capital": {
        "templates": [
            "what is the capital of {e}",
            "what is the capital city of {e}",
            "which city is the capital of {e}",
        ],
        "facts": {
            "france": "paris is the capital",
            "germany": "berlin is the capital",
            "italy": "rome is the capital",
            "spain": "madrid is the capital",
            "japan": "tokyo is the capital",
            "china": "beijing is the capital",
            "russia": "moscow is the capital",
            "canada": "ottawa is the capital",
            "egypt": "cairo is the capital",
            "india": "delhi is the capital",
            "brazil": "brasilia is the capital",
            "australia": "canberra is the capital",
            "greece": "athens is the capital",
            "portugal": "lisbon is the capital",
            "poland": "warsaw is the capital",
            "norway": "oslo is the capital",
            "sweden": "stockholm is the capital",
            "finland": "helsinki is the capital",
            "austria": "vienna is the capital",
            "ireland": "dublin is the capital",
        },
    },

    "color": {
        "templates": [
            "what color is the {e}",
            "what is the color of the {e}",
            "what colour is the {e}",
        ],
        "facts": {
            "sky": "the sky is blue",
            "grass": "the grass is green",
            "snow": "the snow is white",
            "sun": "the sun is yellow",
            "blood": "the blood is red",
            "coal": "the coal is black",
            "banana": "the banana is yellow",
            "orange": "the orange is orange",
            "lemon": "the lemon is yellow",
            "eggplant": "the eggplant is purple",
            "carrot": "the carrot is orange",
            "tomato": "the tomato is red",
            "ocean": "the ocean is blue",
            "chocolate": "the chocolate is brown",
            "lime": "the lime is green",
        },
    },

    "animal_sound": {
        "templates": [
            "what sound does a {e} make",
            "what noise does a {e} make",
            "how does a {e} sound",
        ],
        "facts": {
            "dog": "the dog barks loudly",
            "cat": "the cat meows softly",
            "cow": "the cow moos loudly",
            "duck": "the duck quacks loudly",
            "horse": "the horse neighs loudly",
            "pig": "the pig oinks loudly",
            "lion": "the lion roars loudly",
            "sheep": "the sheep baas softly",
            "wolf": "the wolf howls loudly",
            "snake": "the snake hisses quietly",
            "owl": "the owl hoots softly",
            "bee": "the bee buzzes quietly",
            "frog": "the frog croaks loudly",
            "rooster": "the rooster crows loudly",
        },
    },

    "animal_legs": {
        "templates": [
            "how many legs does  {e} have",
        ],
        "facts": {
            "spider": "it has eight legs",
            "dog": "it has four legs",
            "cat": "it has four legs",
            "bird": "it has two legs",
            "human": "it has two legs",
            "ant": "it has six legs",
            "bee": "it has six legs",
            "octopus": "it has eight legs",
            "horse": "it has four legs",
            "snake": "it has zero legs",
            "crab": "it has ten legs",
            "chicken": "it has two legs",
        },
    },

    "fruit_color": {
        # overlaps conceptually with color but separate phrasing/category tag
        "templates": [
            "what color is a {e} when ripe",
            "what color is a ripe {e}",
        ],
        "facts": {
            "banana": "ripe ones turn yellow",
            "tomato": "ripe ones turn red",
            "lime": "ripe ones stay green",
            "lemon": "ripe ones turn yellow",
            "plum": "ripe ones turn purple",
            "orange": "ripe ones turn orange",
            "mango": "ripe ones turn orange",
            "blueberry": "ripe ones turn blue",
        },
    },

    "weekday": {
        "templates": [
            "what day comes after {e}",
            "what is the day after {e}",
        ],
        "facts": {
            "monday": "tuesday comes next",
            "tuesday": "wednesday comes next",
            "wednesday": "thursday comes next",
            "thursday": "friday comes next",
            "friday": "saturday comes next",
            "saturday": "sunday comes next",
            "sunday": "monday comes next",
        },
    },

    "opposite": {
        "templates": [
            "what is the opposite of {e}",
            "what is the opposite word of {e}",
        ],
        "facts": {
            "hot": "the opposite is cold",
            "big": "the opposite is small",
            "fast": "the opposite is slow",
            "happy": "the opposite is sad",
            "light": "the opposite is dark",
            "up": "the opposite is down",
            "open": "the opposite is closed",
            "old": "the opposite is new",
            "wet": "the opposite is dry",
            "loud": "the opposite is quiet",
            "full": "the opposite is empty",
            "strong": "the opposite is weak",
        },
    },

    "country_language": {
        "templates": [
            "what language do they speak in {e}",
            "what is the main language spoken in {e}",
        ],
        "facts": {
            "france": "they speak french there",
            "germany": "they speak german there",
            "italy": "they speak italian there",
            "spain": "they speak spanish there",
            "japan": "they speak japanese there",
            "china": "they speak chinese there",
            "russia": "they speak russian there",
            "brazil": "they speak portuguese there",
            "portugal": "they speak portuguese there",
            "egypt": "they speak arabic there",
            "greece": "they speak greek there",
            "poland": "they speak polish there",
        },
    },

    "country_continent": {
        "templates": [
            "which continent is {e} in",
            "what continent is {e} located in",
        ],
        "facts": {
            "france": "western europe",
            "egypt": "north africa",
            "japan": "east asia",
            "brazil": "south america",
            "canada": "north america",
            "india": "south asia",
            "australia": "down under",
            "russia": "eastern europe",
            "kenya": "east africa",
            "mexico": "central america",
        },
    },

    "animal_class": {
        "templates": [
            "what kind of animal is  {e}",
            "what type of animal is  {e}",
        ],
        "facts": {
            "dog": "domestic mammal",
            "shark": "ocean predator",
            "eagle": "bird of prey",
            "snake": "cold blooded reptile",
            "frog": "small amphibian",
            "spider": "eight legged arachnid",
            "whale": "large sea mammal",
            "bat": "flying mammal",
            "owl": "nocturnal bird",
            "turtle": "shelled reptile",
        },
    },

    "famous_person_job": {
        "templates": [
            "what did {e} do for a living",
            "what was {e} known for",
        ],
        "facts": {
            "einstein": "theoretical physicist",
            "shakespeare": "english playwright",
            "newton": "mathematician and physicist",
            "darwin": "naturalist and biologist",
            "mozart": "classical composer",
            "picasso": "spanish painter",
            "curie": "pioneering chemist",
            "edison": "prolific inventor",
        },
    },
}

# ---------------------------------------------------------------------------
# 2. Generate all (question, answer, category) triples
# ---------------------------------------------------------------------------

def article_for(word):
    """Return 'an' if word starts with a vowel sound, else 'a'."""
    return "an" if word[0] in "aeiou" else "a"

"""
"capital": {
        "templates": [
            "what is the capital of {e}",
            "what is the capital city of {e}",
            "which city is the capital of {e}",
        ],
        "facts": {
            "france": "paris is the capital",
            "germany": "berlin is the capital",
            "italy": "rome is the capital",
            "spain": "madrid is the capital",
            "japan": "tokyo is the capital",
            "china": "beijing is the capital",
            "russia": "moscow is the capital",
            "canada": "ottawa is the capital",
            "egypt": "cairo is the capital",
            "india": "delhi is the capital",
            "brazil": "brasilia is the capital",
            "australia": "canberra is the capital",
            "greece": "athens is the capital",
            "portugal": "lisbon is the capital",
            "poland": "warsaw is the capital",
            "norway": "oslo is the capital",
            "sweden": "stockholm is the capital",
            "finland": "helsinki is the capital",
            "austria": "vienna is the capital",
            "ireland": "dublin is the capital",
        },
    },
"""
def generate_examples():
    total_examples = list()
    for category in CATEGORIES:
        templates, facts = CATEGORIES.get(category).get("templates"), CATEGORIES.get(category).get("facts")
        for key in facts:
            for question_template in templates:
                question = question_template.format(e = key)
                answer = facts.get(key)
                total_examples.append((question, answer))
    return total_examples
        




def main():
    examples = generate_examples()
    random.shuffle(examples)


    print(f"Total examples generated: {len(examples)}")

    # Vocab stats (word-level)
    q_vocab = set()
    a_vocab = set()
    for ex in examples:
        q_vocab.update(ex[0].split())
        a_vocab.update(ex[1].split())
    print(f"Question vocab size: {len(q_vocab)}")
    print(f"Answer vocab size:   {len(a_vocab)}")
    print(f"Combined vocab size: {len(q_vocab | a_vocab)}")

    lengths_q = [len(ex[0].split()) for ex in examples]
    lengths_a = [len(ex[1].split()) for ex in examples]
    print(f"Question length: min={min(lengths_q)} max={max(lengths_q)} avg={sum(lengths_q)/len(lengths_q):.2f}")
    print(f"Answer length:   min={min(lengths_a)} max={max(lengths_a)} avg={sum(lengths_a)/len(lengths_a):.2f}")

    from collections import Counter
    len_a_counts = Counter(lengths_a)
    print("Answer length distribution (words -> count):")
    for n in sorted(len_a_counts):
        print(f"  {n} word(s): {len_a_counts[n]}")

   
    # train/val split (90/10), stratified-ish by shuffling first
    split_idx = int(len(examples) * 0.9)
    train, val = examples[:split_idx], examples[split_idx:]

    out_dir = Path(__file__).parent
    with open(out_dir / "qa_train.txt", "w") as f:
        for question, answer in train:
            f.write(f"{question}\t{answer}\n")
    with open(out_dir / "qa_val.txt", "w") as f:
        for question, answer in val:
            f.write(f"{question}\t{answer}\n")

    print(f"\nSaved {len(train)} train examples -> qa_train.txt")
    print(f"Saved {len(val)} val examples   -> qa_val.txt")

    print("\nSample examples:")
    for ex in examples[:8]:
        print(f"  Q: {ex[0]:55s} A: {ex[1]:10s} ")


if __name__ == "__main__":
    main()