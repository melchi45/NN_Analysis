"""Synthetic instructions for skills the request set of chapter 6.38 finds
missing: arithmetic, answer formats, rewrites and simple classification.
Writes chat JSON Lines for gpt_train --chat and lm_chat.

    python tools/skill_tasks.py runs/skills --train 8000 --val 300 --test 600 --seed 1

--lang ko writes Korean instructions for eval/requests_ko.jsonl instead
(chapter 6.41): the same families and the same rules, with Korean templates,
words and particles (은/는, 이/가, 을/를 and 와/과 follow the last syllable,
and a number's as it is read in Sino-Korean).

writes PREFIX_train.jsonl, PREFIX_val.jsonl and PREFIX_test.jsonl, one
conversation per line with "task" set to the template family
(arithmetic, word_problem, format, list, rewrite, classify).

With --calculator, every result of an arithmetic or word-problem answer is
written as a calculator call, "7 plus 5 is <<7+5=12>>12." (GSM8K notation,
see include/nn/data/calculator.h): lm_chat --calculator computes the
expression when the model has written "<<7+5=". The random draws are the
same, so the files differ only in these answers.

--arith wide (chapter 6.42) trains the copying the calculator still needs:
more arithmetic and word problems, more three-digit operands, square roots of
2..31 in four wordings, and word problems with more verbs and containers.
--hold-out FILE keeps the arithmetic and word problems of an earlier test
file out of every split, in any wording (the same numbers in the answer), so
a model trained on the new files can be scored on the old test.

Every template differs from the wording of a request in eval/ or uses other
operands and words: the eval items themselves (7 + 5, mouse -> mice, the
door that is open, ...) are excluded, so the request set measures transfer,
not memory. The words and facts below were written for this repository.
"""
import argparse
import json
import random
import re

# ---- arithmetic ---------------------------------------------------------
# Operand pairs that appear in eval/requests_*.jsonl are never generated.
EVAL_PAIRS = {("+", 7, 5), ("-", 15, 8), ("*", 6, 7), ("/", 100, 4), ("*", 9, 9), ("+", 123, 456),
              ("+", 3, 4), ("*", 12, 3), ("half", 50, 0), ("pow", 2, 5)}

CALCULATOR = False  # set by --calculator
WIDE = False  # set by --arith wide (chapter 6.42)

# --arith wide: more three-digit operands, square roots of 2..31 with more
# wordings, and word problems with more verbs and containers. The verbs and
# the container of the request set ("buy", "box"; 샀습니다, 상자) stay out, so
# its two word problems still test wording the model has not seen.
OPS = ["+", "-", "*", "/", "half", "pow", "sqrt"]
OPS_WIDE = ["+", "+", "-", "-", "*", "*", "/", "half", "pow", "sqrt", "sqrt"]
ROOTS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 15, 20]
ROOTS_WIDE = [r for r in range(2, 32) if r != 9]  # 81 is a request-set fact


def draw_operands(rng, op):
    """a, b and the result c of op; --arith wide draws larger operands."""
    if op == "+":
        three = rng.random() >= (0.3 if WIDE else 0.6)
        a, b = (rng.randint(100, 999), rng.randint(100, 999)) if three else (rng.randint(2, 99), rng.randint(2, 99))
        return a, b, a + b
    if op == "-":
        a = rng.randint(5, 999)
        b = rng.randint(1, a - 1)
        return a, b, a - b
    if op == "*":
        if WIDE and rng.random() < 0.5:
            a, b = rng.randint(100, 999), rng.randint(2, 9)
        else:
            a, b = rng.randint(2, 20), rng.randint(2, 20)
        return a, b, a * b
    if op == "/":
        b = rng.randint(2, 12)
        c = rng.randint(2, 99 if WIDE else 30)
        return b * c, b, c
    if op == "half":
        a = 2 * rng.randint(3, 500 if WIDE else 200)
        return a, 0, a // 2
    if op == "pow":
        a, b = rng.choice([(2, 3), (2, 4), (2, 6), (2, 7), (2, 8), (3, 2), (3, 3), (3, 4), (4, 2), (4, 3), (5, 2), (5, 3), (10, 2), (10, 3)])
        return a, b, a ** b
    r = rng.choice(ROOTS_WIDE if WIDE else ROOTS)
    return r * r, 0, r


def result(expr, c):
    """The result c of expr as the answer writes it."""
    return "<<{}={}>>{}".format(expr, c, c) if CALCULATOR else str(c)


SYMBOL = {"plus": "+", "+": "+", "minus": "-", "-": "-", "times": "*", "multiplied by": "*", "*": "*",
          "divided by": "/"}

ITEMS = ["apples", "pencils", "books", "marbles", "cookies", "stickers", "coins", "cards", "balloons", "shells"]
NAMES = ["Tom", "Mia", "Sam", "Lena", "Ravi", "Anna", "Ben", "Yuna", "Omar", "Kate"]


WORDS = {"+": ["plus", "+"], "-": ["minus", "-"], "*": ["times", "multiplied by", "*"], "/": ["divided by"]}
SQRT_Q = ["What is the square root of {a}?", "Calculate the square root of {a}.", "Find the square root of {a}.",
          "How much is the square root of {a}?"]


def arithmetic(rng):
    while True:
        op = rng.choice(OPS_WIDE if WIDE else OPS)
        a, b, c = draw_operands(rng, op)
        if op in WORDS:
            word = rng.choice(WORDS[op]) if len(WORDS[op]) > 1 else WORDS[op][0]
        if (op, a, b) in EVAL_PAIRS:
            continue
        if op == "half":
            q = rng.choice(["What is half of {a}?", "Calculate half of {a}.", "How much is half of {a}?"]).format(a=a)
            return "arithmetic", q, "Half of {} is {}.".format(a, result("{}/2".format(a), c))
        if op == "pow":
            q = rng.choice(["What is {a} to the power of {b}?", "Calculate {a} to the power of {b}."]).format(a=a, b=b)
            return "arithmetic", q, "{} to the power of {} is {}.".format(a, b, result("{}^{}".format(a, b), c))
        if op == "sqrt":
            q = (rng.choice(SQRT_Q) if WIDE else SQRT_Q[0]).format(a=a)
            return "arithmetic", q, "The square root of {} is {}.".format(a, result("sqrt({})".format(a), c))
        q = rng.choice(["What is {a} {w} {b}?", "Calculate {a} {w} {b}.", "How much is {a} {w} {b}?",
                        "Compute {a} {w} {b}.", "{a} {w} {b} = ?"]).format(a=a, w=word, b=b)
        return "arithmetic", q, "{} {} {} is {}.".format(a, word, b, result("{}{}{}".format(a, SYMBOL[word], b), c))


GET_VERBS = ["finds", "is given", "wins", "picks up", "receives"]  # --arith wide; never "buys"
CONTAINERS = [("bag", "bags"), ("jar", "jars"), ("basket", "baskets"), ("pack", "packs"), ("crate", "crates")]  # never "box"


def word_problem(rng):
    item, name = rng.choice(ITEMS), rng.choice(NAMES)
    while True:
        kind = rng.randrange(4)
        a, b = rng.randint(2, 20), rng.randint(2, 15)
        if WIDE and rng.random() < 0.3:
            a, b = rng.randint(20, 99), rng.randint(2, 30)
        if kind == 0 and ("+", a, b) not in EVAL_PAIRS:
            call = result("{}+{}".format(a, b), a + b)
            if WIDE and rng.random() < 0.5:
                verb = rng.choice(GET_VERBS)
                if rng.random() < 0.5:
                    v1 = {"finds": "find", "is given": "am given", "wins": "win", "picks up": "pick up", "receives": "receive"}[verb]
                    return ("word_problem", "I have {} {} and {} {} more. How many {} do I have?".format(a, item, v1, b, item),
                            "You have {} {}.".format(call, item))
                return ("word_problem", "{} has {} {} and {} {} more. How many {} does {} have now?".format(name, a, item, verb, b, item, name),
                        "{} has {} {} now.".format(name, call, item))
            return ("word_problem", "{} has {} {} and gets {} more. How many {} does {} have now?".format(name, a, item, b, item, name),
                    "{} has {} {} now.".format(name, call, item))
        if kind == 1 and a - b >= 2:
            return ("word_problem", "{} had {} {} and gave {} away. How many {} are left?".format(name, a, item, b, item),
                    "{} {} are left.".format(result("{}-{}".format(a, b), a - b), item))
        if kind == 2 and ("*", a, b) not in EVAL_PAIRS:
            one, many = rng.choice(CONTAINERS) if WIDE else CONTAINERS[0]
            return ("word_problem", "A {} holds {} {}. How many {} are in {} {}?".format(one, a, item, item, b, many),
                    "There are {} {} in {} {}.".format(result("{}*{}".format(a, b), a * b), item, b, many))
        if kind == 3:
            return ("word_problem", "{} {} are shared equally among {} friends. How many does each friend get?".format(a * b, item, b),
                    "Each friend gets {} {}.".format(result("{}/{}".format(a * b, b), a), item))


# ---- formats ------------------------------------------------------------
COLORS = [("grass", "Green"), ("snow", "White"), ("coal", "Black"), ("a ripe banana", "Yellow"), ("a ripe tomato", "Red"),
          ("milk", "White"), ("a carrot", "Orange"), ("a lemon", "Yellow"), ("charcoal", "Black"), ("a fire truck", "Red"),
          ("a leaf in summer", "Green"), ("chocolate", "Brown")]
SOUNDS = [("woof", "Dog"), ("moo", "Cow"), ("quack", "Duck"), ("baa", "Sheep"), ("oink", "Pig"), ("neigh", "Horse"),
          ("hoot", "Owl"), ("roar", "Lion")]
YES_NO = [("Is the sun hot?", "Yes."), ("Is snow cold?", "Yes."), ("Can fish swim?", "Yes."), ("Is ice hot?", "No."),
          ("Can a dog fly?", "No."), ("Is water wet?", "Yes."), ("Is the moon made of cheese?", "No."),
          ("Do birds have feathers?", "Yes."), ("Is a rock alive?", "No."), ("Is the ocean salty?", "Yes."),
          ("Do cows lay eggs?", "No."), ("Is a circle square?", "No.")]
NUMBER_FACTS = [("how many legs does a dog have", 4), ("how many wheels does a car have", 4),
                ("how many wheels does a tricycle have", 3), ("how many hours are in a day", 24),
                ("how many sides does a triangle have", 3), ("how many sides does a square have", 4),
                ("how many fingers are on one hand", 5), ("how many seconds are in a minute", 60),
                ("how many legs does a bird have", 2), ("how many eyes does a person have", 2)]
CAPS_WORDS = ["banana", "river", "house", "garden", "music", "planet", "window", "summer", "orange", "table", "pencil"]
CATEGORIES = {
    "vegetables": ["carrots", "potatoes", "onions", "peas", "cabbage", "spinach", "beans"],
    "farm animals": ["cows", "pigs", "sheep", "horses", "chickens", "goats"],
    "musical instruments": ["piano", "guitar", "violin", "drums", "flute", "trumpet"],
    "things in a kitchen": ["a stove", "a sink", "a fridge", "a kettle", "plates", "spoons"],
    "colors of the rainbow": ["red", "orange", "yellow", "green", "blue", "indigo", "violet"],
    "planets": ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"],
    "sports": ["football", "tennis", "swimming", "basketball", "running", "golf"],
}
NUMWORDS = {2: "two", 3: "three", 4: "four"}


def join_and(xs):
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def fmt(rng):
    k = rng.randrange(8)
    if k == 0:
        obj, col = rng.choice(COLORS)
        return "format", "Answer with one word: what color is {}?".format(obj), col + "."
    if k == 1:
        s, a = rng.choice(SOUNDS)
        return "format", "Answer with one word: what animal says '{}'?".format(s), a + "."
    if k == 2:
        q, a = rng.choice(YES_NO)
        return "format", "Answer yes or no: " + q[0].lower() + q[1:], a
    if k == 3:
        q, n = rng.choice(NUMBER_FACTS)
        return "format", "Reply with only the number: {}?".format(q), str(n)
    if k == 4:
        w = rng.choice(CAPS_WORDS)
        return "format", "Write the word '{}' in capital letters.".format(w), w.upper()
    if k == 5:
        while True:
            a = rng.randint(1, 20)
            b = a + rng.randint(3, 6)
            if (a, b) != (1, 5):
                break
        return ("format", "Write the numbers from {} to {}, separated by commas.".format(a, b),
                ", ".join(str(i) for i in range(a, b + 1)))
    if k == 6:
        n = rng.choice([2, 4, 5, 6])
        letters = [chr(ord("A") + i) for i in range(n)]
        return "format", "Write the first {} letters of the English alphabet.".format(n), ", ".join(letters)
    cat = rng.choice(sorted(CATEGORIES))
    n = rng.choice([2, 3, 4])
    xs = rng.sample(CATEGORIES[cat], n)
    return "list", "Name {} {}.".format(NUMWORDS[n], cat), join_and(xs)[0].upper() + join_and(xs)[1:] + "."


# ---- rewrites -----------------------------------------------------------
PLURALS = [("child", "children"), ("foot", "feet"), ("tooth", "teeth"), ("man", "men"), ("woman", "women"),
           ("goose", "geese"), ("person", "people"), ("box", "boxes"), ("city", "cities"), ("leaf", "leaves"),
           ("knife", "knives"), ("baby", "babies"), ("fish", "fish"), ("sheep", "sheep"), ("cat", "cats")]
PASTS = [("eat", "ate"), ("see", "saw"), ("run", "ran"), ("write", "wrote"), ("take", "took"), ("come", "came"),
         ("make", "made"), ("swim", "swam"), ("buy", "bought"), ("think", "thought"), ("sing", "sang"),
         ("play", "played"), ("jump", "jumped"), ("walk", "walked")]
SUBJECTS = [("He", "s"), ("She", "s"), ("My friend", "s"), ("The boy", "s"), ("We", ""), ("They", "")]
REGULAR = [("cook", "cooked", "dinner"), ("paint", "painted", "the fence"), ("clean", "cleaned", "the room"),
           ("visit", "visited", "the museum"), ("watch", "watched", "a film"), ("open", "opened", "the window")]
LIKES = ["tea", "music", "football", "rain", "math", "apples", "winter", "trains"]
ADJS = ["happy", "hungry", "ready", "late", "busy", "cold", "sure", "angry"]
OPPOSITES = [("The room is dark.", "The room is bright."), ("The water is hot.", "The water is cold."),
             ("The box is heavy.", "The box is light."), ("The street is quiet.", "The street is noisy."),
             ("The shop is closed.", "The shop is open."), ("The glass is full.", "The glass is empty."),
             ("The road is wide.", "The road is narrow."), ("The answer is right.", "The answer is wrong.")]
MISSPELLED = [("beleive", "believe"), ("wierd", "weird"), ("definately", "definitely"), ("seperate", "separate"),
              ("occured", "occurred"), ("untill", "until"), ("tommorow", "tomorrow"), ("freind", "friend"),
              ("acheive", "achieve"), ("begining", "beginning")]
SORT_WORDS = ["grape", "lemon", "peach", "melon", "kiwi", "plum", "mango", "fig", "dog", "zebra", "otter",
              "camel", "tiger", "horse", "eagle"]
ORDER_WORDS = ["red", "green", "blue", "four", "five", "six", "sun", "moon", "star", "up", "down", "left"]
ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def words(n):
    if n < 20:
        return ONES[n]
    t, o = divmod(n, 10)
    return TENS[t] + ("-" + ONES[o] if o else "")


def rewrite(rng):
    k = rng.randrange(10)
    if k == 0:
        s, p = rng.choice(PLURALS)
        return "rewrite", "What is the plural of '{}'?".format(s), "The plural of {} is {}.".format(s, p)
    if k == 1:
        v, p = rng.choice(PASTS)
        return "rewrite", "What is the past tense of '{}'?".format(v), "The past tense of {} is {}.".format(v, p)
    if k == 2:
        (subj, s), (v, past, obj) = rng.choice(SUBJECTS), rng.choice(REGULAR)
        return ("rewrite", "Rewrite in the past tense: '{} {}{} {}.'".format(subj, v, s, obj),
                "{} {} {}.".format(subj, past, obj))
    if k == 3:
        x = rng.choice(LIKES)
        subj = rng.choice(["I", "We", "They"])
        return ("rewrite", "Make this sentence negative: '{} like {}.'".format(subj, x),
                "{} do not like {}.".format(subj, x))
    if k == 4:
        adj = rng.choice(ADJS)
        subj, verb = rng.choice([("You", "are"), ("He", "is"), ("She", "is"), ("They", "are")])
        return ("rewrite", "Turn this into a question: '{} {} {}.'".format(subj, verb, adj),
                "{} {} {}?".format(verb.capitalize(), subj.lower(), adj))
    if k == 5:
        a, b = rng.choice(OPPOSITES)
        return "rewrite", "Write the opposite of '{}'".format(a), b
    if k == 6:
        w, c = rng.choice(MISSPELLED)
        return "rewrite", "Correct the spelling: '{}'.".format(w), c
    if k == 7:
        xs = rng.sample(ORDER_WORDS, rng.choice([3, 4]))
        return ("rewrite", "Reverse the order of these words: '{}'.".format(" ".join(xs)), " ".join(reversed(xs)))
    if k == 8:
        xs = rng.sample(SORT_WORDS, 3)
        return ("rewrite", "Put these words in alphabetical order: {}.".format(", ".join(xs)), ", ".join(sorted(xs)))
    while True:
        n = rng.randint(2, 99)
        if n not in (15, 21):
            break
    if rng.random() < 0.5:
        return "rewrite", "Write the number {} in words.".format(n), words(n).capitalize() + "."
    return "rewrite", "Write '{}' as a number.".format(words(n)), str(n)


# ---- classification -----------------------------------------------------
POSITIVE = ["The hotel was clean and the staff were very kind.", "What a great book, I could not put it down.",
            "The concert was amazing and the sound was perfect.", "I am very happy with this phone.",
            "Delicious food and a lovely view."]
NEGATIVE = ["The train was late again and nobody told us why.", "This chair broke after two days.",
            "The film was boring and far too long.", "I waited an hour and the pizza arrived cold.",
            "Rude staff and a dirty room."]
ODD = [("pear", "grape", "hammer", "Hammer is not a fruit."), ("cat", "lamp", "horse", "Lamp is not an animal."),
       ("red", "blue", "chair", "Chair is not a color."), ("piano", "violin", "spoon", "Spoon is not an instrument."),
       ("Monday", "Friday", "April", "April is not a day of the week.")]
STATES = [("steam", "a gas"), ("milk", "a liquid"), ("a stone", "a solid"), ("oxygen", "a gas"), ("juice", "a liquid"),
          ("wood", "a solid")]


def classify(rng):
    k = rng.randrange(5)
    if k == 0:
        pos = rng.random() < 0.5
        t = rng.choice(POSITIVE if pos else NEGATIVE)
        return ("classify", "Is the sentiment of this review positive or negative? '{}'".format(t),
                "Positive." if pos else "Negative.")
    if k == 1:
        a, b, c, ans = rng.choice(ODD)
        xs = [a, b, c]
        rng.shuffle(xs)
        kind = ans.split(" is not ")[1].rstrip(".")
        return "classify", "Which one is not {}: {}?".format(kind, ", ".join(xs)), ans
    if k == 2:
        while True:
            n = rng.randint(2, 99)
            if n != 17:
                break
        return ("classify", "Is {} an even or an odd number?".format(n),
                "{} is an {} number.".format(n, "even" if n % 2 == 0 else "odd"))
    if k == 3:
        while True:
            a, b = rng.randint(1, 9) / 10, rng.randint(1, 99) / 100
            if a != b and (a, b) != (0.5, 0.25):
                break
        xs = [a, b]
        rng.shuffle(xs)
        return "classify", "Which is bigger: {} or {}?".format(*xs), "{} is bigger.".format(max(a, b))
    thing, state = rng.choice(STATES)
    return "classify", "Is {} a solid, a liquid or a gas?".format(thing), "{} is {}.".format(thing.capitalize(), state)


GENERATORS = [(arithmetic, 3), (word_problem, 2), (fmt, 3), (rewrite, 3), (classify, 2)]


# ---- Korean -------------------------------------------------------------
# The same families for eval/requests_ko.jsonl. Its items are excluded as in
# English: EVAL_PAIRS holds the Korean set's operands too (they are the same).

def has_batchim(word):
    """True if the last sound of word closes with a consonant: a Hangul
    syllable with a final consonant, or a number read in Sino-Korean
    (일, 삼, 육, 칠, 팔, and 십, 백, 천, 만 for a final zero)."""
    ch = word[-1]
    if "\uac00" <= ch <= "\ud7a3":
        return (ord(ch) - 0xAC00) % 28 != 0
    if ch.isdigit():
        if ch == "0":
            return True  # 영, 십, 백, 천, 만
        return ch in "13678"
    raise ValueError("no particle rule for " + word)


def josa(word, pair):
    """word with the particle of pair ("은는", "이가", "을를", "과와") that fits it."""
    return word + (pair[0] if has_batchim(word) else pair[1])


KO_WORDS = {"+": "더하기", "-": "빼기", "*": "곱하기", "/": "나누기"}
NATIVE = {2: "두", 3: "세", 4: "네", 5: "다섯", 6: "여섯", 7: "일곱", 8: "여덟", 9: "아홉", 10: "열"}


SQRT_Q_KO = ["{a}의 제곱근은 무엇인가요?", "{a}의 제곱근을 구하세요.", "{a}의 제곱근은 얼마인가요?", "{a}의 제곱근을 계산하세요."]


def arithmetic_ko(rng):
    while True:
        op = rng.choice(OPS_WIDE if WIDE else OPS)
        a, b, c = draw_operands(rng, op)
        if (op, a, b) in EVAL_PAIRS:
            continue
        if op == "half":
            word = rng.choice(["절반", "반"])
            q = rng.choice(["{a}의 {w}은 얼마인가요?", "{a}의 {w}을 구하세요.", "{a}의 {w}은 몇인가요?"]).format(a=a, w=word)
            return "arithmetic", q, "{}의 {}은 {}입니다.".format(a, word, result("{}/2".format(a), c))
        if op == "pow":
            q = rng.choice(["{a}의 {b}제곱은 얼마인가요?", "{a}의 {b}제곱을 구하세요."]).format(a=a, b=b)
            return "arithmetic", q, "{}의 {}제곱은 {}입니다.".format(a, b, result("{}^{}".format(a, b), c))
        if op == "sqrt":
            q = (rng.choice(SQRT_Q_KO) if WIDE else SQRT_Q_KO[0]).format(a=a)
            return "arithmetic", q, "{}의 제곱근은 {}입니다.".format(a, result("sqrt({})".format(a), c))
        word = KO_WORDS[op] if op == "/" or rng.random() < 0.7 else op
        lhs = "{} {} {}".format(a, word, b)
        q = rng.choice(["{t} 얼마인가요?", "{e} 계산하세요.", "{t} 몇인가요?", "{l}의 계산 결과는?", "{l} = ?"]).format(
            l=lhs, e=josa(lhs, "을를"), t=josa(lhs, "은는"))
        return "arithmetic", q, "{} {}입니다.".format(josa(lhs, "은는"), result("{}{}{}".format(a, op, b), c))


ITEMS_KO = [("연필", "자루"), ("책", "권"), ("구슬", "개"), ("쿠키", "개"), ("스티커", "장"), ("동전", "개"),
            ("카드", "장"), ("풍선", "개"), ("조개껍데기", "개"), ("사탕", "개")]
NAMES_KO = ["민수", "지아", "서준", "하윤", "도윤", "수아", "준호", "유나", "태오", "지민"]
GET_VERBS_KO = ["주웠습니다", "얻었습니다", "모았습니다", "선물로 받았습니다"]  # --arith wide; never 샀습니다
CONTAINERS_KO = ["봉지", "바구니", "통", "접시"]  # never 상자


def word_problem_ko(rng):
    (item, unit), name = rng.choice(ITEMS_KO), rng.choice(NAMES_KO)
    while True:
        kind = rng.randrange(4)
        a, b = rng.randint(2, 20), rng.randint(2, 15)
        if WIDE and rng.random() < 0.3:
            a, b = rng.randint(20, 99), rng.randint(2, 30)
        if kind == 0 and ("+", a, b) not in EVAL_PAIRS:
            call = result("{}+{}".format(a, b), a + b)
            if WIDE and rng.random() < 0.5:
                verb = rng.choice(GET_VERBS_KO)
                if rng.random() < 0.5:
                    return ("word_problem", "{} {}{} 있는데 {}{} 더 {}. {} 모두 몇 {}인가요?".format(
                                item, a, josa(unit, "이가"), b, josa(unit, "을를"), verb, josa(item, "은는"), unit),
                            "{} 모두 {}{}입니다.".format(josa(item, "은는"), call, unit))
                return ("word_problem", "{} {} {}{} 가지고 있다가 {}{} 더 {}. 이제 {} 몇 {}인가요?".format(
                            josa(name, "은는"), item, a, josa(unit, "을를"), b, josa(unit, "을를"), verb, josa(item, "은는"), unit),
                        "이제 {} {}{}입니다.".format(josa(item, "은는"), call, unit))
            return ("word_problem", "{} {} {}{} 가지고 있다가 {}{} 더 받았습니다. 이제 {} 몇 {}인가요?".format(
                        josa(name, "은는"), item, a, josa(unit, "을를"), b, josa(unit, "을를"), josa(item, "은는"), unit),
                    "이제 {} {}{}입니다.".format(josa(item, "은는"), call, unit))
        if kind == 1 and a - b >= 2:
            return ("word_problem", "{} {} {}{} 중에서 {}{} 친구에게 주었습니다. 남은 {} 몇 {}인가요?".format(
                        josa(name, "은는"), item, a, unit, b, josa(unit, "을를"), josa(item, "은는"), unit),
                    "남은 {} {}{}입니다.".format(josa(item, "은는"), result("{}-{}".format(a, b), a - b), unit))
        if kind == 2 and ("*", a, b) not in EVAL_PAIRS:
            box = rng.choice(CONTAINERS_KO) if WIDE else CONTAINERS_KO[0]
            bags = NATIVE[b] + " " + box if b in NATIVE and rng.random() < 0.5 else "{}{}".format(b, box)
            call = result("{}*{}".format(a, b), a * b)
            if WIDE and rng.random() < 0.5:
                return ("word_problem", "한 {}에 {} {}{} 들어 있습니다. {}에는 {} 몇 {}인가요?".format(
                            box, josa(item, "이가"), a, unit, bags, josa(item, "이가"), unit),
                        "{}에는 {} 모두 {}{} 있습니다.".format(bags, josa(item, "이가"), call, unit))
            return ("word_problem", "{} 하나에 {} {}{} 담겨 있습니다. {}에 담긴 {} 모두 몇 {}인가요?".format(
                        box, josa(item, "이가"), a, unit, bags, josa(item, "은는"), unit),
                    "{}에 담긴 {} 모두 {}{}입니다.".format(bags, josa(item, "은는"), call, unit))
        if kind == 3:
            return ("word_problem", "{} {}{} 친구 {}명이 똑같이 나누어 가집니다. 한 명이 몇 {}씩 가지나요?".format(
                        item, a * b, josa(unit, "을를"), b, unit),
                    "한 명이 {}{}씩 가집니다.".format(result("{}/{}".format(a * b, b), a), unit))


COLORS_KO = [("잔디", "초록색"), ("눈", "흰색"), ("석탄", "검은색"), ("잘 익은 바나나", "노란색"), ("잘 익은 토마토", "빨간색"),
             ("우유", "흰색"), ("당근", "주황색"), ("레몬", "노란색"), ("숯", "검은색"), ("소방차", "빨간색"),
             ("여름 나뭇잎", "초록색"), ("초콜릿", "갈색")]
SOUNDS_KO = [("멍멍", "개"), ("음매", "소"), ("꽥꽥", "오리"), ("매에", "양"), ("꿀꿀", "돼지"), ("히힝", "말"),
             ("부엉부엉", "부엉이"), ("개굴개굴", "개구리"), ("꼬끼오", "닭"), ("짹짹", "참새")]
YES_NO_KO = [("해는 뜨거운가요?", "예."), ("눈은 차가운가요?", "예."), ("물고기는 헤엄칠 수 있나요?", "예."),
             ("얼음은 뜨거운가요?", "아니오."), ("개는 날 수 있나요?", "아니오."), ("바닷물은 짠가요?", "예."),
             ("달은 치즈로 만들어졌나요?", "아니오."), ("새는 깃털이 있나요?", "예."), ("돌은 살아 있나요?", "아니오."),
             ("소는 알을 낳나요?", "아니오."), ("원은 네모난가요?", "아니오."), ("설탕은 단가요?", "예.")]
NUMBER_FACTS_KO = [("개의 다리는 몇 개인가요", 4), ("자동차의 바퀴는 몇 개인가요", 4), ("세발자전거의 바퀴는 몇 개인가요", 3),
                   ("하루는 몇 시간인가요", 24), ("삼각형의 변은 몇 개인가요", 3), ("사각형의 꼭짓점은 몇 개인가요", 4),
                   ("한 손의 손가락은 몇 개인가요", 5), ("1분은 몇 초인가요", 60), ("새의 다리는 몇 개인가요", 2),
                   ("일주일은 며칠인가요", 7)]
CATEGORIES_KO = {
    "채소": ["당근", "감자", "양파", "완두콩", "양배추", "시금치", "오이"],
    "농장 동물": ["소", "돼지", "양", "말", "닭", "염소"],
    "악기": ["피아노", "기타", "바이올린", "드럼", "플루트", "트럼펫"],
    "부엌에 있는 물건": ["냉장고", "싱크대", "주전자", "접시", "숟가락", "냄비"],
    "무지개 색": ["빨강", "주황", "노랑", "초록", "파랑", "남색", "보라"],
    "행성": ["수성", "금성", "지구", "화성", "목성", "토성", "천왕성", "해왕성"],
    "운동 종목": ["축구", "테니스", "수영", "농구", "달리기", "골프"],
}


def fmt_ko(rng):
    k = rng.randrange(8)
    if k == 0:
        obj, col = rng.choice(COLORS_KO)
        return "format", "한 단어로 답하세요: {} 무슨 색인가요?".format(josa(obj, "은는")), col + "."
    if k == 1:
        s, a = rng.choice(SOUNDS_KO)
        return "format", "한 단어로 답하세요: '{}' 하고 우는 동물은?".format(s), a + "."
    if k == 2:
        q, a = rng.choice(YES_NO_KO)
        return "format", "예 또는 아니오로 답하세요: " + q, a
    if k == 3:
        q, n = rng.choice(NUMBER_FACTS_KO)
        return "format", "숫자로만 답하세요: {}?".format(q), str(n)
    if k == 4:
        w = rng.choice(CAPS_WORDS)
        return "format", "다음 영어 단어를 대문자로 쓰세요: {}".format(w), w.upper()
    if k == 5:
        while True:
            a = rng.randint(1, 20)
            b = a + rng.randint(3, 6)
            if (a, b) != (1, 5):
                break
        return ("format", "{}부터 {}까지의 숫자를 쉼표로 구분해 쓰세요.".format(a, b),
                ", ".join(str(i) for i in range(a, b + 1)))
    if k == 6:
        n = rng.choice([2, 4, 5, 6])
        letters = [chr(ord("A") + i) for i in range(n)]
        return "format", "영어 알파벳의 처음 {} 글자를 쓰세요.".format(NATIVE[n]), ", ".join(letters)
    cat = rng.choice(sorted(CATEGORIES_KO))
    n = rng.choice([2, 3, 4])
    xs = rng.sample(CATEGORIES_KO[cat], n)
    return "list", "{} {} 가지를 말해 주세요.".format(cat, NATIVE[n]), ", ".join(xs) + "입니다."


PAST_KO = [("밥을", "먹는다", "먹었다"), ("책을", "읽는다", "읽었다"), ("방을", "청소한다", "청소했다"),
           ("영화를", "본다", "봤다"), ("케이크를", "만든다", "만들었다"), ("물을", "마신다", "마셨다"),
           ("편지를", "쓴다", "썼다"), ("노래를", "부른다", "불렀다")]
SUBJECTS_KO = ["나는", "그는", "우리는", "동생은", "친구는", "그들은"]
LIKES_KO = ["차", "음악", "축구", "비", "수학", "사과", "겨울", "기차"]
ADJS_KO = [("행복하다", "행복하니"), ("배고프다", "배고프니"), ("바쁘다", "바쁘니"), ("졸리다", "졸리니"),
           ("슬프다", "슬프니"), ("춥다", "춥니"), ("늦었다", "늦었니"), ("준비됐다", "준비됐니")]
OPPOSITES_KO = [("방이 어둡다.", "방이 밝다."), ("물이 뜨겁다.", "물이 차갑다."), ("상자가 무겁다.", "상자가 가볍다."),
                ("거리가 조용하다.", "거리가 시끄럽다."), ("가게가 닫혀 있다.", "가게가 열려 있다."),
                ("컵이 가득 차 있다.", "컵이 비어 있다."), ("길이 넓다.", "길이 좁다."), ("답이 맞다.", "답이 틀리다.")]
MISSPELLED_KO = [("몇일", "며칠"), ("금새", "금세"), ("어떻해", "어떡해"), ("왠일", "웬일"), ("설레임", "설렘"),
                 ("오랫만", "오랜만"), ("희안하다", "희한하다"), ("일부로", "일부러"), ("문안하다", "무난하다"),
                 ("되요", "돼요")]
ORDER_WORDS_KO = ["빨강", "초록", "파랑", "넷", "다섯", "여섯", "해", "달", "별", "위", "아래", "왼쪽"]
SORT_WORDS_KO = ["포도", "레몬", "복숭아", "멜론", "키위", "자두", "망고", "무화과", "고양이", "얼룩말", "수달",
                 "낙타", "호랑이", "오리", "독수리"]
SINO = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
NATIVE_ONES = ["", "하나", "둘", "셋", "넷", "다섯", "여섯", "일곱", "여덟", "아홉"]
NATIVE_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]


def sino(n):
    t, o = divmod(n, 10)
    return ("" if t < 2 else SINO[t]) + ("십" if t else "") + SINO[o]


def native(n):
    t, o = divmod(n, 10)
    return NATIVE_TENS[t] + NATIVE_ONES[o]


def rewrite_ko(rng):
    k = rng.randrange(10)
    if k == 0:
        s, p = rng.choice(PLURALS)
        return "rewrite", "영어 단어 '{}'의 복수형은 무엇인가요?".format(s), "{}의 복수형은 {}입니다.".format(s, p)
    if k == 1:
        v, p = rng.choice(PASTS)
        return "rewrite", "영어 동사 '{}'의 과거형은 무엇인가요?".format(v), "{}의 과거형은 {}입니다.".format(v, p)
    if k == 2:
        subj, (obj, now, past) = rng.choice(SUBJECTS_KO), rng.choice(PAST_KO)
        return ("rewrite", "과거형으로 바꿔 쓰세요: '{} {} {}.'".format(subj, obj, now), "{} {} {}.".format(subj, obj, past))
    if k == 3:
        x, subj = rng.choice(LIKES_KO), rng.choice(["나는", "우리는", "그들은"])
        return ("rewrite", "이 문장을 부정문으로 바꾸세요: '{} {} 좋아한다.'".format(subj, josa(x, "을를")),
                "{} {} 좋아하지 않는다.".format(subj, josa(x, "을를")))
    if k == 4:
        (adj, q), subj = rng.choice(ADJS_KO), rng.choice(["너는", "그는", "그녀는", "동생은"])
        return "rewrite", "이 문장을 의문문으로 바꾸세요: '{} {}.'".format(subj, adj), "{} {}?".format(subj, q)
    if k == 5:
        a, b = rng.choice(OPPOSITES_KO)
        return "rewrite", "'{}'의 반대 뜻 문장을 쓰세요.".format(a), b
    if k == 6:
        w, c = rng.choice(MISSPELLED_KO)
        return "rewrite", "맞춤법을 고치세요: '{}'.".format(w), c
    if k == 7:
        xs = rng.sample(ORDER_WORDS_KO, rng.choice([3, 4]))
        return "rewrite", "다음 단어들의 순서를 거꾸로 쓰세요: '{}'.".format(" ".join(xs)), " ".join(reversed(xs))
    if k == 8:
        xs = rng.sample(SORT_WORDS_KO, 3)
        return "rewrite", "다음 단어를 가나다순으로 정렬하세요: {}.".format(", ".join(xs)), ", ".join(sorted(xs))
    while True:
        n = rng.randint(2, 99)
        if n not in (15, 21):
            break
    if rng.random() < 0.5:
        return "rewrite", "숫자 {} 한글로 쓰세요.".format(josa(str(n), "을를")), "{}({}).".format(sino(n), native(n))
    w = native(n)
    return "rewrite", "'{}'{} 숫자로 쓰세요.".format(w, josa(w, "을를")[len(w):]), str(n)


POSITIVE_KO = ["호텔이 깨끗하고 직원들이 정말 친절했어요.", "책이 너무 재미있어서 손에서 놓을 수가 없었어요.",
               "공연이 멋졌고 음향도 완벽했어요.", "이 휴대폰에 아주 만족합니다.", "음식이 맛있고 경치도 아름다웠어요."]
NEGATIVE_KO = ["기차가 또 늦었는데 아무도 이유를 알려 주지 않았어요.", "이 의자는 이틀 만에 부서졌어요.",
               "영화가 지루하고 너무 길었어요.", "한 시간을 기다렸는데 피자가 다 식어서 왔어요.", "직원은 불친절하고 방은 더러웠어요."]
ODD_KO = [("배", "포도", "망치", "과일"), ("고양이", "램프", "토끼", "동물"), ("빨강", "파랑", "의자", "색"),
          ("피아노", "바이올린", "숟가락", "악기"), ("월요일", "금요일", "사월", "요일")]
STATES_KO = [("수증기", "기체"), ("우유", "액체"), ("돌", "고체"), ("산소", "기체"), ("주스", "액체"), ("나무", "고체")]


def classify_ko(rng):
    k = rng.randrange(5)
    if k == 0:
        pos = rng.random() < 0.5
        t = rng.choice(POSITIVE_KO if pos else NEGATIVE_KO)
        return "classify", "이 후기의 감정은 긍정인가요 부정인가요? '{}'".format(t), "긍정입니다." if pos else "부정입니다."
    if k == 1:
        a, b, c, kind = rng.choice(ODD_KO)
        xs = [a, b, c]
        rng.shuffle(xs)
        return ("classify", "다음 중 {} 아닌 것은? {}".format(josa(kind, "이가"), ", ".join(xs)),
                "{} {} 아닙니다.".format(josa(c, "은는"), josa(kind, "이가")))
    if k == 2:
        while True:
            n = rng.randint(2, 99)
            if n != 17:
                break
        return ("classify", "{} 짝수인가요 홀수인가요?".format(josa(str(n), "은는")),
                "{} {}입니다.".format(josa(str(n), "은는"), "짝수" if n % 2 == 0 else "홀수"))
    if k == 3:
        while True:
            a, b = rng.randint(1, 9) / 10, rng.randint(1, 99) / 100
            if a != b and (a, b) != (0.5, 0.25):
                break
        xs = [a, b]
        rng.shuffle(xs)
        return ("classify", "{} {} 중 어느 것이 더 큰가요?".format(josa(str(xs[0]), "과와"), xs[1]),
                "{} 더 큽니다.".format(josa(str(max(a, b)), "이가")))
    thing, state = rng.choice(STATES_KO)
    return "classify", "{} 고체, 액체, 기체 중 무엇인가요?".format(josa(thing, "은는")), "{} {}입니다.".format(josa(thing, "은는"), state)


GENERATORS_KO = [(arithmetic_ko, 3), (word_problem_ko, 2), (fmt_ko, 3), (rewrite_ko, 3), (classify_ko, 2)]


# Families with thousands of distinct requests: their test and validation
# requests never occur in training. The other families have only tens to a
# few hundred distinct requests and are drawn freely in every split, so their
# test accuracy measures fit; the request set in eval/ measures transfer.
HELD_OUT_TASKS = {"arithmetic", "word_problem"}


def numbers_key(task, answer):
    """task and the numbers of an answer: the same computation in any wording."""
    return task, tuple(re.findall(r"\d+", answer))


def make(rng, n, held_out, unique, generators=GENERATORS, held_numbers=frozenset()):
    """n conversations; arithmetic and word problems not in held_out. unique:
    no such request twice, and each is added to held_out (test, validation).
    held_numbers: computations (numbers_key) that no wording may ask."""
    out = []
    weights = [w for _, w in generators]
    while len(out) < n:
        g = rng.choices([g for g, _ in generators], weights)[0]
        task, q, a = g(rng)
        if task in HELD_OUT_TASKS:
            if q in held_out or (held_numbers and numbers_key(task, a) in held_numbers):
                continue
            if unique:
                held_out.add(q)
        out.append({"task": task, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_prefix", help="writes PREFIX_train.jsonl, PREFIX_val.jsonl, PREFIX_test.jsonl")
    ap.add_argument("--train", type=int, default=8000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--calculator", action="store_true", help="write arithmetic results as calculator calls")
    ap.add_argument("--lang", choices=["en", "ko"], default="en", help="language of the instructions")
    ap.add_argument("--arith", choices=["basic", "wide"], default="basic",
                    help="wide: larger operands, more square roots and word-problem wordings, more of both (chapter 6.42)")
    ap.add_argument("--hold-out", nargs="*", default=[], metavar="JSONL",
                    help="conversation files whose requests no split may contain (an earlier test file)")
    args = ap.parse_args()
    global CALCULATOR, WIDE
    CALCULATOR = args.calculator
    WIDE = args.arith == "wide"
    rng = random.Random(args.seed)
    held_out = set()
    held_numbers = set()  # an earlier test's computations stay out in every wording
    for path in args.hold_out:
        with open(path, encoding="utf-8") as f:
            for row in (json.loads(line) for line in f if line.strip()):
                held_out.add(row["messages"][0]["content"])
                if row["task"] in HELD_OUT_TASKS:
                    held_numbers.add(numbers_key(row["task"], row["messages"][1]["content"]))
    # Test and validation first, so that their arithmetic requests are held out.
    gens = GENERATORS_KO if args.lang == "ko" else GENERATORS
    if WIDE:  # arithmetic 3 -> 4, word problems 2 -> 3
        gens = [(g, w + 1 if g in (arithmetic, word_problem, arithmetic_ko, word_problem_ko) else w) for g, w in gens]
    splits = {"test": make(rng, args.test, held_out, True, gens, held_numbers),
              "val": make(rng, args.val, held_out, True, gens, held_numbers),
              "train": make(rng, args.train, held_out, False, gens, held_numbers)}
    for name, rows in splits.items():
        with open("{}_{}.jsonl".format(args.out_prefix, name), "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("{}_{}.jsonl: {} conversations".format(args.out_prefix, name, len(rows)))


if __name__ == "__main__":
    main()
