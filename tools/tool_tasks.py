#!/usr/bin/env python3
"""Synthetic conversations that teach a model when to call a tool (chapter 11.7).

    python tools/tool_tasks.py tools --train 60000 --val 600

writes tools_train.jsonl and tools_val.jsonl in the chat format, half Korean and
half English. About half of the requests need a tool:

  [@1 image] How many cars are there?
      <<detect(@1)=3 persons, 1 car>>I see 1 car.
  What is 17 times 23?
      17 times 23 is <<17*23=391>>391.

and the others need none, although many speak about people, cars, numbers or
pictures. The results of detect are made up; no picture is involved. Arithmetic,
formats, rewrites and classification come from skill_tasks.py. Requests of
eval/tool_requests.jsonl and eval/tool_requests_2.jsonl, which measure the result,
are left out.
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_tasks as skills  # noqa: E402

TYPES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]  # the order of describe_objects()
PLURAL = {"person": "persons", "bus": "buses"}


def plural(t):
    return PLURAL.get(t, t + "s")


def draw_result(rng, obj):
    """Counts as detect gives them, and its text. What was asked for is there in
    two of three pictures, whatever it is: else "no" is a good guess for a truck."""
    n = {}
    for t in TYPES:
        asked = t == obj or (obj == "vehicle" and t != "person" and rng.random() < 0.4)
        if rng.random() < (0.66 if asked else 0.45 if t in ("person", "car") else 0.2):
            n[t] = rng.choice([1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 24])
    text = ", ".join("{} {}".format(c, t if c == 1 else plural(t)) for t, c in n.items())
    return n, text or "nothing"


# ---- English --------------------------------------------------------------
EN_WORDS = {
    "person": ["person", "people", "persons", "humans", "pedestrians", "men and women", "visitors", "folks", "individuals"],
    "bicycle": ["bicycles", "bikes", "cyclists"], "car": ["cars", "automobiles", "passenger cars"],
    "motorcycle": ["motorcycles", "motorbikes", "scooters"], "bus": ["buses", "coaches"], "truck": ["trucks", "lorries"],
    "vehicle": ["vehicles", "vehicles of any kind"],
}
EN_ONE = {"person": ["a person", "a human", "a pedestrian", "a man", "a woman"], "bicycle": ["a bicycle", "a bike"], "car": ["a car", "an automobile"],
          "motorcycle": ["a motorcycle", "a motorbike"], "bus": ["a bus"], "truck": ["a truck", "a lorry"], "vehicle": ["a vehicle"]}
EN_COUNT = ["How many {w} are in {p}?", "How many {w} are there in {p}?", "How many {w} can you see in {p}?", "How many {w} do you see?", "How many {w} are there?",
            "How many {w} are visible in {p}?", "How many {w} appear in {p}?", "Count the {w} in {p}.", "Count all {w}.", "Please count the {w}.", "Number of {w} in {p}?",
            "What is the number of {w} in {p}?", "Tell me the number of {w}.", "Tell me how many {w} are in {p}.", "Can you count the {w}?", "{w}: how many?",
            "I want to know how many {w} there are.", "How many {w} did you find in {p}?", "How many {w} altogether?", "How many {w} are on the street?",
            "Find out how many {w} are in {p}.", "Say how many {w} {p} shows.", "the count of {w} please", "And how many {w}?", "how many {w} now", "How many {w} are waiting there?",
            "Get me the count of {w}.", "Total number of {w}?", "Let me know how many {w} there are in {p}."]
EN_IS = ["Is there {o} in {p}?", "Is there {o}?", "Is {o} in {p}?", "Do you see {o}?", "Do you see {o} in {p}?", "Can you see {o} in {p}?", "Does {p} show {o}?", "Is {o} visible in {p}?",
         "Check if there is {o} in {p}.", "Tell me if you see {o}.", "Does {o} appear in {p}?", "Look for {o} in {p}.", "Is there {o} on the street?", "Find {o} in {p}.", "Has {p} got {o}?",
         "I wonder if {o} is there.", "Please check for {o}."]
EN_ANY = ["Are there any {w} in {p}?", "Are there {w}?", "Any {w} in {p}?", "Any {w}?", "Do you see any {w}?", "Can you see {w}?", "Are {w} visible in {p}?", "Does {p} contain {w}?", "Are there {w} on the road?"]
EN_WHO = ["Is anyone in {p}?", "Is someone there?", "Is somebody in {p}?", "Do you see anyone?", "Anyone there?", "Is anybody around?", "Is nobody there?", "Can you see somebody?", "Is {p} empty of people?", "Check if someone is in {p}."]
EN_CROWD = ["How many are there?", "What is the headcount?", "Headcount please.", "How crowded is {p}?", "Is it crowded?", "How busy is it?", "How full is the place?", "How big is the crowd in {p}?", "How many heads do you count?"]
EN_PIC = ["the picture", "the picture", "this picture", "the image", "this image", "the photo", "this photo", "the photograph", "the snapshot", "it", "the scene", "the shot"]
EN_NTH = [["the first picture", "the first image", "the first photo", "picture 1", "image 1", "photo 1", "the 1st picture", "picture one", "the first one"],
          ["the second picture", "the second image", "the second photo", "picture 2", "image 2", "photo 2", "the 2nd picture", "picture two", "the second one", "the other picture"]]
EN_LEAD = ["", "", "", "", "", "", "Please: ", "Hey, ", "Hi! ", "OK, ", "So, ", "Look at this. ", "One question: ", "Now: ", "Quick question. "]


def en_list(n, types):
    xs = ["{} {}".format(n[t], t if n[t] == 1 else plural(t)) for t in types if n.get(t)]
    return xs[0] if len(xs) == 1 else skills.join_and(xs) if xs else ""


def en_say(n, obj):
    if obj == "vehicle":
        return en_list(n, TYPES[1:]) or "no vehicles"
    c = n.get(obj, 0)
    name = "person" if obj == "person" and c == 1 else "people" if obj == "person" else obj if c == 1 else plural(obj)
    return "{} {}".format(c or "no", name)


def en_look(rng, images, noun=None):
    """noun: (one, many) of something that detect does not know, in the same sentences."""
    obj = "noun" if noun else rng.choice(["person"] * 5 + ["car"] * 3 + ["truck", "truck", "bus", "bus", "motorcycle", "motorcycle", "bicycle", "bicycle", "vehicle"])
    which = None
    if images == 2 and rng.random() < 0.75:
        which = rng.randrange(2)
    p = rng.choice(EN_NTH[which]) if which is not None else rng.choice(["the pictures", "both pictures", "the images", "these photos"]) if images == 2 else rng.choice(EN_PIC)
    r = rng.random()
    yes_no = False
    if r < 0.5:
        q = rng.choice([t for t in EN_COUNT if which is None or "{p}" in t])
    elif r < 0.9 or obj != "person":
        q, yes_no = rng.choice([t for t in EN_IS + EN_ANY if which is None or "{p}" in t]), True
    else:
        q, yes_no = rng.choice([t for t in EN_WHO if which is None or "{p}" in t]), True
    if obj == "person" and rng.random() < 0.1:
        q, yes_no = rng.choice([t for t in EN_CROWD if which is None or "{p}" in t]), False
    q = q.format(w=noun[1] if noun else rng.choice(EN_WORDS[obj]), o=noun[0] if noun else rng.choice(EN_ONE[obj]), p=p)
    if which is not None and p not in q:
        return en_look(rng, images, noun)
    if which is not None and rng.random() < 0.2:
        q = "In {}, {}".format(p, q[0].lower() + q[1:].replace(" in " + p, ""))
    lead = rng.choice(EN_LEAD)
    q = lead + (q[0].upper() + q[1:] if not lead or lead[-2] in ".!" else q[0].lower() + q[1:])
    return q, obj, which, yes_no


def en_answer(parts, obj, yes_no):
    """parts: (picture or None, counts)."""
    if len(parts) > 1:
        return " ".join("Picture {}: {}.".format(i + 1, en_say(n, obj)) for i, n in parts)
    s = "I see {}.".format(en_say(parts[0][1], obj))
    if yes_no:
        s = ("No, " if en_say(parts[0][1], obj).startswith("no ") else "Yes, ") + s
    return s


EN_THING = """dog cat tree bird chair house window flower horse bottle table sign bag phone boat lamp cow sheep duck rabbit tiger elephant bear mouse spider bee fish snake
frog monkey lion pig goat hen apple banana orange cake pizza sandwich egg cup plate fork spoon knife glass pan door wall roof tower bridge road cloud star mountain river lake
hat shirt shoe coat glove umbrella book pen pencil letter box key clock watch ring coin ball doll kite balloon guitar piano drum camera computer screen printer robot plane helicopter
rocket ship train tram ladder hammer nail rope bucket broom brush towel pillow blanket bed sofa shelf stone brick fence gate flag statue fountain bench bin candle mirror picture frame
leaf mushroom carrot potato tomato onion cookie wheel tyre helmet tent sled tunnel button ticket stamp basket""".split()
EN_IRREGULAR = {"sheep": "sheep", "mouse": "mice", "fish": "fish", "leaf": "leaves", "knife": "knives", "shelf": "shelves"}


def en_noun(rng):
    w = rng.choice(EN_THING)
    many = EN_IRREGULAR.get(w) or w + ("es" if w[-1] in "sxh" or w in ("potato", "tomato") else "s")
    return ("an " if w[0] in "aeiou" else "a ") + w, many


EN_ABOUT = ["What color is the {v}?", "What color are the {vs}?", "What is the {m} wearing?", "What is the {m} doing?", "Who is the {m}?", "Who is the {m} in the middle?", "How old is the {m}?", "Is the {m} happy?", "What brand is the {v}?",
            "What is the license plate of the {v}?", "Is the {v} moving?", "Is the {v} new?", "What is the weather like in the photo?", "Is it day or night in the picture?", "Where was this picture taken?", "When was this photo taken?",
            "Describe the picture.", "What is in the background?", "What does the text in the picture say?", "Is it sunny in the picture?", "Is the street wet?", "Crop the picture.", "Save the image.", "Rotate the photo.", "Send me the picture.",
            "Is this picture sharp?", "Do you like the picture?", "Delete this photo.", "How big is the image?", "Nice picture!", "I took this photo.", "Which {v} is the fastest?", "Is the {m} tall?", "Make the photo smaller."]
EN_TALK = ["How much does a {v} cost?", "What is a {v}?", "What is a {v} used for?", "My brother has a {v}.", "I want to buy a {v}.", "How fast can a {v} go?", "How do I repair a {v}?", "Is a {v} expensive?", "Who invented the {v}?", "I came by {v}.",
           "Is a {v} heavier than a {v2}?", "What does a {v} look like?", "How many seats does a {v} have?", "How many doors does a {v} have?", "How long does a {v} last?", "I like {vs}.", "{vs} are loud.", "Tell me a story about a {v}.", "Why do {vs} need fuel?",
           "Spell the word {v}.", "What rhymes with {v}?", "Where can I rent a {v}?", "My {v} is broken.", "The {v} was late today.", "How many people work here?", "How many people live in France?", "How many people are on Earth?", "People are strange.",
           "Why do people sleep?", "How many people speak Korean?", "What makes people happy?", "I met many people today.", "Are people animals?", "How many friends do you have?", "Someone called me.", "Nobody likes rain.", "He is a nice person."]
EN_ADJ = ["big", "fast", "slow", "cheap", "old", "safe", "loud", "heavy", "clean", "useful", "popular", "modern"]
EN_MORE = {"big": "bigger", "fast": "faster", "slow": "slower", "cheap": "cheaper", "old": "older", "safe": "safer", "loud": "louder", "heavy": "heavier", "clean": "cleaner"}
EN_YOU = ["happy", "tired", "human", "alive", "a machine", "a program", "smart", "angry", "ready", "busy", "my friend", "a doctor", "from Korea", "bored", "there", "an expert", "hungry", "serious", "a teacher", "sleepy"]
EN_CAN = ["swim", "dance", "read minds", "cook", "sing", "speak French", "live forever", "see in the dark", "breathe under water", "jump high", "run fast", "drive at night"]
EN_WH = ["Who painted this?", "Who sent this picture?", "Who owns the {v}?", "Who parked the {v}?", "Who is your teacher?", "Who won the game?", "Who drew this picture?", "When was the {v} built?", "When did people learn to write?", "When does the {v} arrive?",
         "Where do {vs} come from?", "Where does the {v} go?", "Why is the {v} late?", "Why are {vs} red?", "How does a {v} work?", "How do I clean a {v}?", "How do I park a {v}?", "How heavy is a {v}?", "How tall are people?", "How old is the oldest person?",
         "What is the best {v}?", "What is inside a {v}?", "What is the plural of {v}?", "Translate '{v}' into German.", "Translate '{v}' into Korean.", "How do you say {v} in Spanish?", "Write a sentence about a {v}.", "Write a song about {vs}.", "Explain how {vs} work.",
         "Draw a {v}.", "Compare a {v} and a {v2}.", "I lost my {v}.", "We saw a {v} yesterday.", "I sold my {v} last week.", "She drives a {v}.", "He fell off his {v}.", "Let us take the {v}.", "People love {vs}.", "People talk too much.", "How many people live in {c}?",
         "How many people were born in {c}?", "How many {vs} are sold in {c}?", "How many people visit {c}?", "Do people in {c} drive {vs}?"]
EN_PLACE = ["Germany", "Spain", "Seoul", "London", "Canada", "Brazil", "my town", "India", "Busan", "Africa", "New York", "Egypt"]


def en_talk(rng):
    vs = rng.sample(["car", "truck", "bus", "bicycle", "motorcycle", "bike", "taxi", "van", "person", "train"], 2)
    v, v2 = vs
    many = {"bus": "buses", "person": "people"}.get(v, v + "s")
    r = rng.random()
    if r < 0.15:
        a = rng.choice(EN_ADJ)
        return rng.choice(["Is a {} {} than a {}?", "Are you sure that a {} is {} than a {}?", "Which is true: a {} is {} than a {}?"]).format(v, EN_MORE.get(a, "more " + a), v2)
    if r < 0.22:
        return rng.choice(["Is a {} {}?", "Why is a {} {}?", "How {1} is a {0}?"]).format(v, rng.choice(EN_ADJ))
    if r < 0.37:
        return rng.choice(["Are you {}?", "Are you really {}?", "Is it true that you are {}?", "I think you are {}."]).format(rng.choice(EN_YOU))
    if r < 0.47:
        return rng.choice(["Can people {}?", "Can you {}?", "Can a person {}?", "Do people {}?", "Why do people {}?"]).format(rng.choice(EN_CAN))
    if r < 0.57:
        return "How many {} does a {} have?".format(en_noun(rng)[1], v)
    return rng.choice(EN_WH).format(v=v, v2=v2, vs=many, c=rng.choice(EN_PLACE))


EN_NUMBERS = ["My phone number is {a}.", "I was born in {y}.", "The bus number is {a}.", "It is {h} o'clock.", "Call me at {h}.", "I live at number {a}.", "The code is {a}{b}.", "Page {a} is missing.", "I am {a} years old.", "The train leaves at {h}.", "See you in {h} minutes.",
              "My flight is number {a}.", "We won {h} to {b2}.", "The year {y} was good.", "I need seat {a}.", "Chapter {h} is the best.", "It costs {a} dollars.", "Is {a} your lucky number?"]
EN_CHAT = ["Hi", "Hello", "Hey there", "Good morning", "Good evening", "How are you?", "Thank you", "Thanks!", "Great, thanks.", "Well done.", "Bye", "See you later", "OK", "Yes", "No", "What is your name?", "Who are you?", "What can you do?", "Help me", "Who made you?",
           "Are you a robot?", "Tell me a joke.", "Sing a song.", "What day is it today?", "How is the weather?", "Will it rain tomorrow?", "What time is lunch?", "What is the capital of France?", "What is the capital of Korea?", "Where is Paris?", "Who wrote Hamlet?", "Why is grass green?",
           "How do birds fly?", "What is the tallest mountain?", "What is love?", "Play some music.", "Turn on the light.", "Open the door.", "I am hungry.", "I am tired.", "What should I cook?", "Translate hello into Korean.", "Write a letter.", "Write a story.", "What is the news?",
           "How far is the moon?", "When does the shop open?", "Remind me tomorrow.", "Stop.", "Never mind.", "That is wrong.", "Are you sure?", "Really?", "I do not understand.", "Say that again.", "What is water made of?", "Recommend a book.", "Where are my keys?", "What is the meaning of life?"]
EN_SELF = "I can count people and vehicles in a picture, and calculate."
EN_ONLY = "I can only count people and vehicles in a picture."
EN_NOPIC = "There is no picture."


def en_none(rng, images):
    r = rng.random()
    v = {k: rng.choice(["car", "truck", "bus", "bicycle", "motorcycle", "bike", "taxi", "van"]) for k in ("v", "v2")}
    v["vs"] = "buses" if v["v"] == "bus" else v["v"] + "s"
    v["m"] = rng.choice(["man", "woman", "person", "girl", "boy", "driver"])
    num = dict(a=rng.randint(2, 999), b=rng.randint(10, 99), b2=rng.randint(0, 3), h=rng.randint(1, 12), y=rng.randint(1950, 2030))
    if not images and r < 0.25:
        return en_look(rng, 1)[0], EN_NOPIC
    if images and r < 0.18:
        return en_look(rng, images, en_noun(rng))[0], EN_ONLY
    if images and r < 0.38:
        return rng.choice(EN_ABOUT).format(**v), EN_ONLY
    if r < 0.58:
        return rng.choice(EN_TALK).format(**v) if rng.random() < 0.35 else en_talk(rng), EN_SELF
    if r < 0.68:
        return rng.choice(EN_NUMBERS).format(**num), EN_SELF
    if r < 0.86:
        return rng.choice(EN_CHAT), EN_SELF
    return rng.choice([skills.fmt, skills.rewrite, skills.classify])(rng)[1:]


# ---- Korean ---------------------------------------------------------------
KO_WORDS = {
    "person": ["사람", "사람", "사람", "인물", "보행자", "행인", "손님", "남자", "여자"], "bicycle": ["자전거"], "car": ["차", "차", "자동차", "승용차"], "motorcycle": ["오토바이", "바이크"],
    "bus": ["버스"], "truck": ["트럭", "화물차"], "vehicle": ["차량", "탈것"],
}
KO_NAME = {"person": ("사람", "명"), "bicycle": ("자전거", "대"), "car": ("차", "대"), "motorcycle": ("오토바이", "대"), "bus": ("버스", "대"), "truck": ("트럭", "대")}
KO_COUNT = ["몇 {u}이야?", "몇 {u} 있어?", "몇 {u} 있나요?", "몇 {u} 보여?", "몇 {u}인지 알려줘", "몇 {u}인가요?", "몇 {u} 있는지 말해줘", "총 몇 {u}이야?", "전부 몇 {u}?", "몇 {u}", "몇 {u} 나와?", "몇 {u}이나 돼?", "몇 {u} 있는지 세어 줘", "몇 {u} 있습니까?", "얼마나 많아?", "얼마나 있어?"]
KO_TELL = ["{w} 수 알려줘", "{w} 수를 세어 줘", "{w} 세어 줘", "{w} 세줘", "{w}의 수는?", "{w} 숫자를 말해줘", "{w} 개수 좀", "{w}를 모두 세어 주세요", "{w} 카운트해 줘", "{w} 수가 어떻게 돼?", "{w} 수를 구해줘", "{w} 수 확인해줘"]
KO_IS = ["있어?", "있나요?", "있니?", "있는지 봐줘", "있는지 알려줘", "보여?", "보이나요?", "보이는지 확인해줘", "나왔어?", "나와 있어?", "찍혔어?", "찍혔나요?", "있는지 확인해 줘", "있습니까?", "없어?", "없나요?", "보이니?", "있는지 찾아줘"]
KO_WHO = ["누가 있어?", "누구 있어?", "누가 보여?", "아무도 없어?", "누가 나왔어?", "누군가 있는지 확인해줘", "누가 있는지 알려줘", "누가 서 있어?", "아무도 안 보여?"]
KO_CROWD = ["인원수 알려줘", "인원이 몇이야?", "몇 명이야?", "총 인원은?", "얼마나 혼잡해?", "사람이 많아?", "붐비는 편이야?", "인원 세어 줘", "전체 몇 명?", "모두 몇 사람이야?"]
KO_PIC = ["", "", "", "사진에 ", "사진에서 ", "이 사진에 ", "이 사진에서 ", "그림에 ", "이미지에 ", "이 이미지에서 ", "여기 ", "여기에 ", "화면에 ", "사진 속에 ", "길에 ", "지금 "]
KO_NTH = [["첫 번째 사진에 ", "첫 번째 사진에서 ", "첫번째 사진에 ", "첫 사진에 ", "1번 사진에 ", "1번 사진에서 ", "1번 이미지에 ", "사진 1에 ", "첫 번째 그림에서 ", "앞 사진에 ", "1번에 "],
          ["두 번째 사진에 ", "두 번째 사진에서 ", "두번째 사진에 ", "2번 사진에 ", "2번 사진에서 ", "2번 이미지에 ", "사진 2에 ", "두 번째 그림에서 ", "뒤 사진에 ", "두 번째 이미지에 ", "2번에 "]]
KO_BOTH = ["두 사진에 ", "사진마다 ", "각 사진에 ", "사진들에 ", "두 장에 모두 "]
KO_LEAD = ["", "", "", "", "", "", "혹시 ", "저기, ", "그럼 ", "안녕, ", "자, ", "질문이 있어. ", "이것 좀 봐줘. "]


def josa(word, a, b):
    o = (ord(word[-1]) - 0xAC00) % 28
    return word + (a if o else b)


def ko_say(n, obj):
    if obj == "vehicle":
        xs = ["{} {}대".format(KO_NAME[t][0], n[t]) for t in TYPES[1:] if n.get(t)]
        return ", ".join(xs) + "가 보입니다." if xs else "차량은 보이지 않습니다."
    name, unit = KO_NAME[obj]
    c = n.get(obj, 0)
    if not c:
        return josa(name, "은", "는") + " 보이지 않습니다."
    return "{} {}{} 보입니다.".format(josa(name, "이", "가"), c, unit)


def ko_look(rng, images, noun=None):
    obj = "noun" if noun else rng.choice(["person"] * 5 + ["car"] * 3 + ["truck", "truck", "bus", "bus", "motorcycle", "motorcycle", "bicycle", "bicycle", "vehicle"])
    which = None
    if images == 2 and rng.random() < 0.75:
        which = rng.randrange(2)
    where = rng.choice(KO_NTH[which]) if which is not None else rng.choice(KO_BOTH) if images == 2 else rng.choice(KO_PIC)
    w = noun or rng.choice(KO_WORDS[obj])
    subj = rng.choice([josa(w, "이", "가")] * 3 + [josa(w, "은", "는"), w, w + ("들이" if obj == "person" else "")])
    u = rng.choice(["명", "명", "명", "사람"]) if obj == "person" and w != "사람" else "명" if obj == "person" else rng.choice(["개", "개", "마리"]) if noun else "대"
    r = rng.random()
    yes_no = False
    if obj == "person" and r < 0.1:
        q = where + rng.choice(KO_CROWD)
    elif obj == "person" and r < 0.2:
        q, yes_no = where + rng.choice(KO_WHO), True
    elif r < 0.45:
        q = where + subj + " " + rng.choice(KO_COUNT).format(u=u)
    elif r < 0.62:
        q = where + rng.choice(KO_TELL).format(w=w).replace("를 모두", josa(w, "을", "를")[len(w):] + " 모두")
    else:
        q, yes_no = where + rng.choice([subj, subj, w + "도", "혹시 " + subj]) + " " + rng.choice(KO_IS), True
    if rng.random() < 0.15:
        q = q.rstrip("?")
    q = re.sub("(대|개|마리)이(야|나)", r"\1\2", q)  # 몇 대야, 몇 대나
    return re.sub(" +", " ", rng.choice(KO_LEAD) + q), obj, which, yes_no


def ko_answer(parts, obj, yes_no):
    if len(parts) > 1:
        return " ".join("{}번 사진: {}".format(i + 1, ko_say(n, obj)) for i, n in parts)
    s = ko_say(parts[0][1], obj)
    if yes_no:
        s = ("아니요, " if "않습니다" in s else "네, ") + s
    return s


KO_THING = """개 강아지 고양이 나무 새 의자 집 창문 꽃 말 병 탁자 표지판 가방 전화기 배 가로등 소 양 오리 토끼 호랑이 코끼리 곰 쥐 거미 벌 물고기 뱀 개구리 원숭이 사자 돼지 염소 닭 사과 바나나 케이크 피자 달걀 컵 접시
포크 숟가락 칼 유리잔 냄비 문 벽 지붕 탑 다리 구름 별 산 강 호수 모자 셔츠 신발 외투 장갑 우산 책 연필 편지 상자 열쇠 시계 반지 동전 공 인형 연 풍선 기타 피아노 북 카메라 컴퓨터 화면 로봇 비행기 헬리콥터 로켓 기차
사다리 망치 못 밧줄 양동이 빗자루 수건 베개 이불 침대 소파 선반 돌 벽돌 울타리 깃발 동상 분수 벤치 쓰레기통 촛불 거울 나뭇잎 버섯 당근 감자 토마토 양파 과자 바퀴 헬멧 텐트 터널 단추 표 우표 바구니 간판 신호등 유모차""".split()
KO_ABOUT = ["{v} 색깔이 뭐야?", "{v} 색이 뭐예요?", "{m} 무슨 옷을 입었어?", "{m} 뭐 하고 있어?", "{m} 누구야?", "가운데 {m} 누구야?", "{m} 몇 살이야?", "{m} 웃고 있어?", "{v} 어느 회사 거야?", "{v} 번호판 읽어줘", "{v} 움직이고 있어?", "{v} 새 거야?", "사진 속 날씨가 어때?", "낮이야 밤이야?",
            "이 사진 어디서 찍었어?", "언제 찍은 사진이야?", "사진을 설명해줘", "배경에 뭐가 있어?", "사진에 있는 글자를 읽어줘", "사진 잘라줘", "사진 저장해줘", "사진 돌려줘", "사진 보내줘", "사진이 선명해?", "사진 마음에 들어?", "이 사진 지워줘", "사진 크기가 어떻게 돼?", "사진 예쁘다", "내가 찍은 사진이야", "사진을 작게 해줘", "{m} 키가 커?", "길이 젖어 있어?"]
KO_TALK = ["{v} 얼마야?", "{v} 가격이 얼마야?", "{v}란 뭐야?", "{v}는 어디에 써?", "우리 형은 {v}가 있어", "{v} 사고 싶어", "{v}는 얼마나 빨라?", "{v} 고치는 법 알려줘", "{v}는 비싸?", "{v}는 누가 발명했어?", "{v} 타고 왔어", "{v}가 {v2}보다 무거워?", "{v}는 좌석이 몇 개야?", "{v} 문은 몇 개야?",
           "나는 {v}를 좋아해", "{v}는 시끄러워", "{v} 이야기를 해줘", "{v} 빌리는 곳 알려줘", "내 {v}가 고장 났어", "오늘 {v}가 늦게 왔어", "여기서 일하는 사람은 몇 명이야?", "프랑스에는 몇 명이 살아?", "지구에는 사람이 몇 명 살아?", "사람은 왜 자?", "사람은 신기해", "한국어를 쓰는 사람은 몇 명이야?",
           "오늘 사람을 많이 만났어", "사람도 동물이야?", "친구가 몇 명이야?", "누가 전화했어", "그 사람은 친절해", "가족이 몇 명이야?", "좋은 사람이 되고 싶어"]
KO_ADJ = ["커", "빨라", "느려", "싸", "오래됐어", "안전해", "시끄러워", "무거워", "깨끗해", "편해", "유명해", "좋아"]
KO_YOU = ["행복해", "피곤해", "인간이야", "살아 있어", "기계야", "프로그램이야", "똑똑해", "화났어", "준비됐어", "바빠", "내 친구야", "의사야", "한국에서 왔어", "심심해", "거기 있어", "배고파", "선생님이야", "졸려"]
KO_CAN = ["수영할 수 있어", "춤출 수 있어", "요리할 수 있어", "노래할 수 있어", "영원히 살 수 있어", "어두운 데서 볼 수 있어", "물속에서 숨 쉴 수 있어", "높이 뛸 수 있어", "빨리 달릴 수 있어"]
KO_WH = ["이거 누가 그렸어?", "이 사진 누가 보냈어?", "{v} 주인이 누구야?", "{v} 누가 세웠어?", "선생님이 누구야?", "누가 이겼어?", "{v}는 언제 만들어졌어?", "{v}는 언제 와?", "{v}는 어디로 가?", "{v}는 어디에서 만들어?", "{v}는 왜 늦어?", "{v}는 왜 빨간색이야?", "{v}는 어떻게 움직여?",
         "{v} 청소는 어떻게 해?", "{v} 주차는 어떻게 해?", "{v}는 얼마나 무거워?", "사람은 키가 얼마나 커?", "제일 나이 많은 사람은 몇 살이야?", "제일 좋은 {v}는 뭐야?", "{v} 안에 뭐가 있어?", "'{v}'를 영어로 번역해줘", "'{v}'를 일본어로 말해줘", "{v}로 문장을 만들어줘", "{v}에 대한 노래를 써줘",
         "{v} 그려줘", "{v}와 {v2}를 비교해줘", "{v}를 잃어버렸어", "어제 {v}를 봤어", "지난주에 {v}를 팔았어", "누나는 {v}를 운전해", "{v}에서 넘어졌어", "{v} 타고 가자", "사람들은 {v}를 좋아해", "사람들은 말이 많아", "{c}에는 사람이 몇 명 살아?", "{c} 인구가 얼마나 돼?", "{c}에서는 {v}가 몇 대 팔려?",
         "{c}에 몇 명이 여행 가?", "{c} 사람들도 {v}를 타?", "{v}하고 {v2}는 뭐가 달라?", "{v} 면허는 어떻게 따?"]
KO_PLACE = ["독일", "스페인", "서울", "런던", "캐나다", "브라질", "우리 동네", "인도", "부산", "아프리카", "뉴욕", "이집트"]


def ko_talk(rng):
    v, v2 = rng.sample(["자동차", "차", "트럭", "버스", "자전거", "오토바이", "택시", "기차"], 2)
    r = rng.random()
    if r < 0.15:
        return "{} {}보다 {}?".format(josa(v, "이", "가"), v2, rng.choice(KO_ADJ))
    if r < 0.22:
        return "{} {}?".format(josa(v, "은", "는"), rng.choice(KO_ADJ))
    if r < 0.37:
        return rng.choice(["너 {}?", "너는 {}?", "너 정말 {}?", "혹시 너 {}?"]).format(rng.choice(KO_YOU))
    if r < 0.47:
        return rng.choice(["사람은 {}?", "사람이 {}?", "너 {}?", "사람들은 {}?"]).format(rng.choice(KO_CAN))
    if r < 0.57:
        return rng.choice(["{} {} 몇 개야?", "{}에는 {} 몇 개 있어?"]).format(v, josa(rng.choice(KO_THING), "이", "가"))
    return ko_fix(rng.choice(KO_WH).format(v=v, v2=v2, c=rng.choice(KO_PLACE)))


def ko_fix(s):
    """The particles of the only vehicle that ends in a consonant."""
    for a, b in (("트럭란", "트럭이란"), ("트럭는", "트럭은"), ("트럭가", "트럭이"), ("트럭를", "트럭을"), ("트럭와", "트럭과"), ("트럭로", "트럭으로"), ("트럭'를", "트럭'을")):
        s = s.replace(a, b)
    return s


KO_NUMBERS = ["내 전화번호는 {a}번이야", "나는 {y}년에 태어났어", "버스 번호는 {a}번이야", "지금은 {h}시야", "{h}시에 전화해줘", "우리 집은 {a}번지야", "비밀번호는 {a}{b}야", "{a}쪽이 없어", "나는 {a}살이야", "기차는 {h}시에 떠나", "{h}분 뒤에 봐", "{h}대 {b2}으로 이겼어", "{y}년은 좋았어", "{a}번 자리가 필요해", "{h}장이 제일 재미있어", "{a}원이야"]
KO_CHAT = ["안녕", "안녕하세요", "좋은 아침", "잘 지내?", "고마워", "고맙습니다", "감사합니다", "잘했어", "수고했어", "안녕히 계세요", "또 봐", "응", "네", "아니", "이름이 뭐야?", "너는 누구야?", "뭐 할 수 있어?", "도와줘", "누가 만들었어?", "로봇이야?", "농담 해줘", "노래 불러줘", "오늘 무슨 요일이야?", "오늘 날씨 어때?", "내일 비 와?",
           "점심 언제 먹어?", "프랑스 수도는 어디야?", "한국의 수도는?", "파리는 어디에 있어?", "햄릿은 누가 썼어?", "풀은 왜 초록색이야?", "새는 어떻게 날아?", "가장 높은 산은?", "사랑이 뭐야?", "음악 틀어줘", "불 켜줘", "문 열어줘", "배고파", "피곤해", "뭐 먹을까?", "안녕을 영어로 번역해줘", "편지 써줘", "이야기 써줘", "오늘 뉴스 알려줘",
           "달은 얼마나 멀어?", "가게 언제 열어?", "내일 알려줘", "그만", "됐어", "틀렸어", "확실해?", "정말?", "모르겠어", "다시 말해줘", "물은 뭘로 만들어져?", "책 추천해줘", "내 열쇠 어디 있어?", "시 한 편 써줘"]
KO_SELF = "저는 사진 속 사람과 차량을 세고 계산을 할 수 있습니다."
KO_ONLY = "저는 사진에서 사람과 차량만 셀 수 있습니다."
KO_NOPIC = "사진이 없습니다."


def ko_none(rng, images):
    r = rng.random()
    v = {k: rng.choice(["자동차", "차", "트럭", "버스", "자전거", "오토바이", "택시"]) for k in ("v", "v2")}
    v["m"] = rng.choice(["저 남자", "저 여자", "이 사람", "그 사람", "저 아이", "운전사"])
    num = dict(a=rng.randint(2, 999), b=rng.randint(10, 99), b2=rng.randint(0, 3), h=rng.randint(1, 12), y=rng.randint(1950, 2030))
    if not images and r < 0.25:
        return ko_look(rng, 1)[0], KO_NOPIC
    if images and r < 0.18:
        return ko_look(rng, images, rng.choice(KO_THING))[0], KO_ONLY
    if images and r < 0.38:
        return rng.choice(KO_ABOUT).format(**v), KO_ONLY
    if r < 0.58:
        return ko_fix(rng.choice(KO_TALK).format(**v)) if rng.random() < 0.35 else ko_talk(rng), KO_SELF
    if r < 0.68:
        return rng.choice(KO_NUMBERS).format(**num), KO_SELF
    if r < 0.86:
        return rng.choice(KO_CHAT), KO_SELF
    return rng.choice([skills.fmt_ko, skills.rewrite_ko, skills.classify_ko])(rng)[1:]


# ---- both -----------------------------------------------------------------
def conversation(rng):
    """task, number of pictures, request, answer"""
    ko = rng.random() < 0.5
    r = rng.random()
    if r < 0.38:
        images = 1 if rng.random() < 0.8 else 2
        q, obj, which, yes_no = (ko_look if ko else en_look)(rng, images)
        calls, parts = "", []
        for i in [which] if which is not None else range(images):
            n, text = draw_result(rng, obj)
            calls += "<<detect(@{})={}>>".format(i + 1, text)
            parts.append((i, n))
        return "detect", images, q, calls + (ko_answer if ko else en_answer)(parts, obj, yes_no)
    images = 0 if rng.random() < 0.35 else 1 if rng.random() < 0.85 else 2
    if r < 0.58:
        make = rng.choice([skills.arithmetic_ko, skills.word_problem_ko] if ko else [skills.arithmetic, skills.word_problem])
        return ("calc", images) + make(rng)[1:]
    return ("none", images) + tuple((ko_none if ko else en_none)(rng, images))


def key(text):
    return re.sub("[^0-9a-z가-힣+*/-]", "", text.lower())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_prefix")
    ap.add_argument("--train", type=int, default=60000)
    ap.add_argument("--val", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-chars", type=int, default=156, help="leave out longer conversations (for --block 160)")
    args = ap.parse_args()
    skills.CALCULATOR = True
    skills.WIDE = True
    held = set()
    for name in ("tool_requests.jsonl", "tool_requests_2.jsonl"):
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", name), encoding="utf-8") as f:
            held |= {key(json.loads(line)["request"]) for line in f}
    rng = random.Random(args.seed)
    seen = set()
    for name, n in (("val", args.val), ("train", args.train)):
        longest, rows = 0, 0
        with open("{}_{}.jsonl".format(args.out_prefix, name), "w", encoding="utf-8", newline="\n") as f:
            while rows < n:
                task, images, q, a = conversation(rng)
                if key(q) in held or (name == "train" and (images, q) in seen):
                    continue
                marked = "".join("[@{} image] ".format(i + 1) for i in range(images)) + q
                if len(marked) + len(a) + 3 > args.max_chars:
                    continue
                if name == "val":
                    seen.add((images, q))
                q = marked
                f.write(json.dumps({"task": task, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}, ensure_ascii=False) + "\n")
                longest = max(longest, len(q) + len(a) + 3)
                rows += 1
        print("{}_{}.jsonl: {} conversations, the longest has {} characters".format(args.out_prefix, name, n, longest))


if __name__ == "__main__":
    main()
