#!/usr/bin/env python3
"""Synthetic requests about cameras, to train the model that reads them (chapter 10.5).

    python tools/request_tasks.py requests --train 60000 --val 1000

writes requests_train.jsonl and requests_val.jsonl in the chat format. The user
message is a request as prepare_request() leaves it (small letters, @1 for a
camera, $1 for a time); the answer is the kind and the object: "loiter person".
Requests of eval/camera_requests.jsonl, which measure the result, are left out.
"""
import argparse
import json
import os
import random
import re

# --- Korean -----------------------------------------------------------------
KO_OBJ = {
    "person": ["사람", "사람들", "인물", "보행자", "행인", "누군가", "인원", "남자", "여자", "직원", "손님", "아이"],
    "vehicle": ["차", "차량", "자동차", "차들", "차량들"],
    "car": ["승용차"],
    "truck": ["트럭", "화물차", "트럭들"],
    "bus": ["버스", "버스들"],
    "motorcycle": ["오토바이", "바이크", "스쿠터"],
    "bicycle": ["자전거", "자전거들"],
}
KO_WHERE = ["", "", "", "영상에 ", "영상에서 ", "화면에 ", "화면에서 ", "카메라에 ", "카메라에서 ", "전체 카메라에서 ", "모든 카메라에서 ", "전체 화면에서 ", "여기 ", "지금 ", "현재 ", "혹시 ", "지금 화면에 ", "영상들 중에 "]
KO_AT = ["@1에 ", "@1에서 ", "@1 에서 ", "@1 에 ", "@1 ", "@1 앞에 ", "@1 앞에서 ", "@1 쪽에 ", "@1 근처에서 ", "@1 화면에 ", "@1 영상에서 ", "지금 @1에 ", "@1에는 "]
KO_END = ["", "", "", "요", "?", "?", ".", "!", " 부탁해", " 부탁해요", " 좀"]
KO_DO = ["알려줘", "알려 줘", "알려주세요", "보여줘", "보여주세요", "찾아줘", "찾아 줘", "찾아주세요", "찾아봐", "찾아봐줘", "확인해줘", "확인 해줘", "확인해주세요", "확인 부탁", "골라줘", "말해줘", "봐줘", "봐주세요", "체크해줘", "분석해줘", "분석해주세요", "검색해줘", "조회해줘"]
KO_WATCH = ["알려줘", "바로 알려줘", "알림 줘", "계속 봐줘", "지켜봐줘", "지켜봐", "감시해줘", "확인해줘", "확인 해줘", "확인", "찾아줘", "말해줘", "경고해줘", "체크해줘", "알려주세요", "감지해줘", "추적해줘", "모니터링해줘"]
KO_IS = ["있어", "있나", "있나요", "있는지", "있습니까", "있니", "보여", "보이나", "보이나요", "보이는지", "나와", "나오나요", "나오는지", "찍혔어", "찍혔나요", "찍혔는지", "들어왔어", "들어왔나요", "들어왔는지", "지나가는지", "지나갔어", "남아 있어", "남아 있나요", "남아 있는지", "잡혀", "잡히는지", "서 있는지", "없는지", "없어", "왔어", "왔는지", "세워져 있어", "주차돼 있어"]
KO_WHICH = ["있는 ", "보이는 ", "나오는 ", "찍힌 ", "나온 ", "잡힌 ", "들어온 ", "지나가는 ", "서 있는 ", "세워진 ", "주차된 "]
KO_VIEW = ["영상", "영상을", "카메라", "카메라를", "화면", "화면을", "화면만", "카메라만", "곳", "곳을", "데", "장면", "채널", "채널을", "카메라가 어디야", "곳이 어디야", "카메라 어디야", "데가 어디야", "곳이 있나", "데 있어", "카메라 있어"]
KO_COUNT = ["몇 명이야", "몇 명 있어", "몇 명", "몇 명인지", "몇 명 있는지", "몇 명 보여", "몇이야", "몇 대야", "몇 대 있어", "몇 대", "몇 대인지", "몇 대 있는지", "몇 대나 있어", "몇 대 서 있어", "몇 개야", "수", "수를 세어줘", "수 세어줘", "수 세줘", "수는", "수 알려줘", "수를 알려줘", "숫자 알려줘", "대수 알려줘", "대수", "개수 알려줘", "개수", "명수 알려줘", "총 몇 명이야", "전부 몇 대야", "세어줘", "세어봐", "세줘", "세어 줘", "카운트해줘", "얼마나 있어", "얼마나 많아", "몇이나 있어", "몇 명이나 있어"]
KO_PEOPLE = ["인원수", "인원 수", "인원", "사람 수", "몇 명 있어", "몇 명이야", "총 인원", "현재 인원", "전체 인원수", "몇 명 보여", "총 몇 명", "몇 사람이 있어", "몇 사람이야", "사람이 얼마나 많아", "얼마나 붐벼", "얼마나 혼잡해", "붐비는 정도", "혼잡도"]
KO_STAY = ["배회하는", "배회 하는", "배회중인", "서성이는", "서성거리는", "머무는", "머무르는", "머물러 있는", "머물고 있는", "어슬렁거리는", "얼쩡대는", "맴도는", "기웃거리는", "돌아다니는", "계속 있는", "가만히 있는", "가만히 서 있는", "안 움직이는", "움직이지 않는", "떠나지 않는", "안 가는", "가지 않는", "나가지 않는", "안 나가는", "계속 서 있는", "서 있는", "앉아 있는", "그대로 있는", "멈춰 있는", "정지해 있는", "자리를 안 뜨는", "체류하는", "주차한", "세워둔", "주차된", "방치된"]
KO_STAY_V = ["배회하는지", "배회 하는지", "배회하면", "서성이는지", "서성이면", "서성거리면", "머무는지", "머무르면", "머무르는지", "머물면", "어슬렁거리면", "얼쩡대면", "맴돌면", "맴도는지", "기웃거리면", "계속 있는지", "계속 있으면", "가만히 있는지", "안 움직이면", "움직이지 않으면", "안 가면", "안 떠나면", "나가지 않으면", "안 나가면", "안 나가는지", "서 있으면", "서 있는지", "멈춰 있으면", "멈춰 있는지", "그대로면", "그대로 있으면", "그대로인지", "체류하면", "있으면", "있는지"]
KO_TIME = ["$1 이상 ", "$1 이상의 ", "$1이상 ", "$1 넘게 ", "$1 동안 ", "$1 초과해서 ", "$1보다 오래 ", "$1 지나도 ", "$1 이상 한자리에 ", "$1 내내 ", "$1 이상 같은 곳에서 ", "$1 이상 계속 "]
KO_LONG = ["", "", "오래 ", "오랫동안 ", "너무 오래 ", "한참 ", "장시간 ", "계속 ", "수상하게 ", "한자리에 오래 ", "이상하게 "]
KO_ELSE = ["다른 카메라에", "다른 카메라에서", "다른 카메라에도", "다른 화면에", "다른 화면에서도", "다른 영상에", "다른 곳에", "다른 곳에서도", "다른 데", "다른 데에도", "다른 채널에서", "또 다른 카메라에", "나머지 카메라에", "옆 카메라에", "어느 카메라에", "또 어디에", "다른 쪽에도"]
KO_ELSE_V = ["있는지", "있어", "있나", "있나요", "나오는지", "나와", "나왔는지", "나왔어", "나타나는지", "나타났어", "보이는지", "보여", "찍혔는지", "찍혔나", "잡히는지", "지나갔는지", "갔는지", "이동했는지", "식별되는지", "인식되는지", "identification 되는지", "재식별 되는지", "매칭되는지", "등장하는지"]
KO_SAME = ["같은 사람이 여러 카메라에 있는지", "같은 사람 찾아줘", "같은 인물 찾아줘", "동일인 찾아줘", "동일인인지", "동일 인물인지", "동일한 사람이 여러 화면에 나오는지", "같은 사람인지", "비슷한 사람 찾아줘", "닮은 사람 찾아줘", "비슷한 옷 입은 사람 찾아줘", "카메라끼리 같은 사람을 비교해줘", "카메라 사이에 동일 인물 매칭", "여러 카메라에서 사람을 따라가줘", "사람 이동 경로 추적", "이동 경로를 알려줘", "어느 카메라로 이동했는지", "사람을 카메라 넘어서 추적"]
KO_GO = ["사람 어디 갔어", "사람이 어디로 갔는지", "사람이 어디로 이동했어", "사람을 따라가줘", "사람 추적해줘", "사람 동선 알려줘", "사람이 어느 쪽으로 갔는지", "인물이 또 나오는지", "인물 추적", "사람과 같은 사람", "사람과 비슷한 사람", "사람하고 닮은 사람", "에 나온 사람 찾아줘 다른 카메라에서"]
KO_NONE = ["안녕", "안녕하세요", "반가워", "고마워", "고맙습니다", "수고했어", "잘했어", "오늘 날씨 어때", "내일 비 와", "지금 몇 시야", "오늘 며칠이야", "이름이 뭐야", "너는 누구야", "뭐 할 수 있어", "도와줘", "사용법 알려줘", "녹화해줘", "녹화 시작", "녹화 중지해줘", "녹화 파일 보여줘", "영상 저장해줘", "비밀번호 바꿔줘", "암호 변경해줘", "로그인해줘", "계정 추가해줘", "카메라 추가해줘", "카메라 삭제해줘", "카메라 검색해줘", "카메라 재부팅해줘", "재시작해줘", "펌웨어 업데이트해줘", "펌웨어 버전 알려줘", "ip 주소 알려줘", "ip 바꿔줘", "시간 맞춰줘", "시간 설정해줘", "화질 올려줘", "해상도 바꿔줘", "밝기 올려줘", "어둡게 해줘", "소리 켜줘", "소리 꺼줘", "볼륨 올려줘", "마이크 켜줘", "확대해줘", "줌 해줘", "왼쪽으로 돌려줘", "전체 화면으로 해줘", "화면 닫아줘", "스냅샷 찍어줘", "캡처해줘", "설정 열어줘", "언어 바꿔줘", "번역해줘", "노래 틀어줘", "농담해줘", "점심 뭐 먹지", "주식 알려줘", "뉴스 알려줘", "계산해줘", "연기 나는지 봐줘", "화재 감지해줘", "문이 열려 있는지", "불이 켜져 있어", "개가 있는지", "고양이 찾아줘", "가방 찾아줘", "얼굴 인식해줘", "번호판 읽어줘", "온도 알려줘", "네트워크 상태 알려줘", "연결이 안 돼", "화면이 안 나와", "왜 느려", "에러가 나", "취소", "그만", "멈춰", "네", "아니", "ㅋㅋ", "테스트", "영상이 끊겨", "카메라가 꺼졌어", "저장 공간 얼마나 남았어", "전원 꺼줘"]

# --- English ----------------------------------------------------------------
EN_OBJ = {
    "person": ["person", "people", "somebody", "someone", "anyone", "anybody", "a person", "persons", "a human", "humans", "pedestrians", "a pedestrian", "a man", "a woman", "men", "individuals", "visitors", "a guy", "staff"],
    "vehicle": ["vehicle", "vehicles", "a vehicle", "any vehicle", "traffic"],
    "car": ["car", "cars", "a car", "any car"],
    "truck": ["truck", "trucks", "a truck", "any truck", "lorries", "a lorry"],
    "bus": ["bus", "buses", "a bus"],
    "motorcycle": ["motorcycle", "motorcycles", "a motorcycle", "motorbikes", "a motorbike", "scooters"],
    "bicycle": ["bicycle", "bicycles", "a bicycle", "bikes", "a bike", "cyclists"],
}
EN_FIND = ["show me the cameras with {o}", "show cameras with {o}", "which cameras show {o}", "which camera has {o}", "which cameras have {o}", "what cameras see {o}", "find {o}", "find {o} on the cameras", "find all {o}", "find the cameras that show {o}", "search for {o}", "look for {o}", "detect {o}", "locate {o}", "spot {o}", "is there {o}", "are there {o}", "is there {o} on any camera", "are there any {o}", "is {o} there", "is {o} on camera", "do you see {o}", "can you see {o}", "can you see any {o}", "any {o}", "any {o} here", "any {o} right now", "any {o} on screen", "where is {o}", "where are {o}", "where do you see {o}", "where can {o} be seen", "check for {o}", "check if there is {o}", "check whether {o} is visible", "check if {o} is there", "tell me where {o} is", "tell me which cameras show {o}", "tell me if you see {o}", "see if there is {o}", "see whether {o} is present", "pictures with {o}", "videos with {o}", "analyze the videos that show {o}", "analyze cameras with {o}", "list cameras with {o}", "views with {o}", "which view contains {o}", "which screens show {o}", "has {o} come in", "did {o} enter", "is {o} present", "{o} visible", "pick the cameras where {o} appears", "which channels have {o}", "is {o} still there", "is {o} parked"]
EN_COUNT = ["how many {o}", "how many {o} are there", "how many {o} do you see", "how many {o} can you see", "how many {o} are visible", "how many {o} are on the cameras", "how many {o} are there now", "how many {o} are parked", "count {o}", "count the {o}", "count all {o}", "count {o} please", "number of {o}", "the number of {o}", "tell me the number of {o}", "what is the number of {o}", "what's the number of {o}", "total {o}", "total number of {o}", "{o} count", "give me the {o} count", "give me a count of {o}", "how much {o}", "how many {o} in total", "tell me how many {o}", "tell me how many {o} there are", "what is the {o} count"]
EN_CROWD = ["headcount", "head count", "what is the headcount", "give me the headcount", "how crowded is it now", "how busy is it", "is it crowded", "how full is it", "occupancy", "what is the occupancy", "how many are there", "how many are inside"]
EN_STAY = ["loiters", "is loitering", "loitering", "lingers", "is lingering", "lingering", "stays", "is staying", "staying", "stays there", "hangs around", "hanging around", "is hanging around", "hanging about", "wanders", "wandering", "wandering around", "wanders around", "waits", "waiting", "is waiting", "stands still", "standing still", "standing there", "stands around", "standing around", "remains", "remaining", "does not move", "not moving", "does not leave", "doesn't leave", "won't leave", "has not left", "sits there", "sitting there", "is there", "stops", "stopped", "parked", "is parked", "stays in one place", "stays put", "keeps standing", "roams around", "roaming"]
EN_TIME = ["for more than $1", "for over $1", "for at least $1", "longer than $1", "more than $1", "over $1", "for $1", "for longer than $1", "$1 or more", "for $1 or longer", "beyond $1", "after $1", "within $1"]
EN_LONG = ["", "", "", "too long", "for long", "for a long time", "for a while", "suspiciously"]
EN_WATCH = ["tell me if {s}", "tell me when {s}", "let me know if {s}", "let me know when {s}", "alert me if {s}", "alert me when {s}", "warn me if {s}", "notify me when {s}", "notify me if {s}", "check if {s}", "check whether {s}", "watch whether {s}", "watch if {s}", "see if {s}", "inform me when {s}", "report if {s}", "{s}", "is {s}", "has {s}", "find {s}", "detect {s}", "watch for {s}", "look out for {s}", "keep an eye on {s}", "monitor {s}", "any {s}", "anyone {s}"]
EN_SAME = ["find the same person on other cameras", "is the same person on another camera", "same person on several cameras", "same person on different cameras", "is this person on another camera", "is this person somewhere else", "track a person across cameras", "track people across cameras", "track people between cameras", "follow the person from camera to camera", "follow people across all cameras", "re-identify the person", "re-identify people", "reidentification", "identify the same people", "identify the person on other cameras", "compare people between cameras", "compare the people on all cameras", "find similar people on the cameras", "find people who look alike", "who looks alike on the cameras", "match the person with other cameras", "match persons across views", "has this person been on another camera", "was this person seen elsewhere", "did this person appear on another view", "which other cameras saw this person", "link the same person over the cameras", "does anybody show up on more than one camera", "is anyone seen on two cameras"]
EN_SAME_AT = ["is the person from @1 on another camera", "is the person at @1 on another camera", "is the person on @1 somewhere else", "find the person of @1 on other cameras", "find the person from @1 elsewhere", "where did the person at @1 go", "where did the person from @1 go", "where else is the person from @1", "where else did the man from @1 appear", "follow the person from @1", "track the person from @1", "track the man at @1 on the other cameras", "did the person at @1 appear on another camera", "did the woman from @1 show up on another camera", "was the person of @1 seen on other cameras", "has the person at @1 been anywhere else", "does the person in @1 appear elsewhere", "does the guy on @1 show up on other views", "who looks like the person at @1", "find people similar to the one at @1", "identify the person of @1 on the other cameras", "check if the person at @1 is on another camera", "check whether the person in @1 is identified on other cameras", "compare the person on @1 with the other cameras", "which camera did the person from @1 move to"]
EN_NONE = ["hi", "hello there", "good morning", "thank you", "thanks", "well done", "how is the weather", "will it rain today", "what is the time", "what day is it", "what is your name", "who made you", "what can you do", "help", "help me", "start the recording", "stop recording", "record this", "save the video", "show the recordings", "change the password", "set a new password", "log in", "add a camera", "delete the camera", "search for cameras", "restart the camera", "reboot", "update the firmware", "which firmware version", "what is the ip address", "change the ip address", "set the time", "sync the clock", "raise the quality", "change the resolution", "make it brighter", "make it darker", "turn on the sound", "turn off the audio", "volume up", "mute", "zoom in", "zoom out", "turn left", "full screen", "close the window", "take a snapshot", "take a picture", "open the settings", "change the language", "translate this", "play music", "tell me a joke", "what should i eat", "show me the news", "is there smoke", "is there a fire", "is the gate open", "are the lights on", "is there a dog", "find the cat", "find my bag", "read the license plate", "recognize the face", "what is the temperature", "is the network ok", "the camera is offline", "why is it slow", "the picture is frozen", "there is an error", "cancel", "stop", "never mind", "yes", "no", "ok", "test", "how much space is left", "turn off the camera", "what is the frame rate", "which camera is this", "delete all videos", "print this page", "send an email"]


def ends_open(word):
    """True if the last syllable has no final consonant."""
    c = ord(word[-1])
    return 0xAC00 <= c <= 0xD7A3 and (c - 0xAC00) % 28 == 0


def ko_subject(rng, word):
    o = ends_open(word)
    return word + rng.choice(["가" if o else "이"] * 4 + ["는" if o else "은", "도", "", ""])


def korean(rng):
    kind = rng.choice(["find", "find", "count", "loiter", "loiter", "same", "same", "none"])
    at = rng.random() < 0.35
    where = rng.choice(KO_AT if at else KO_WHERE)
    if kind == "none":
        text = rng.choice(KO_NONE)
        if at:
            text = rng.choice(["@1 ", "@1 에서 ", "@1에 "]) + text
        return text + rng.choice(KO_END), "none"
    if kind == "same":
        r = rng.random()
        who = rng.choice(["사람", "사람", "인물", "남자", "여자", "그 사람", "저 사람", "이 사람"])
        if at and r < 0.35:
            text = rng.choice(["@1의 ", "@1 ", "@1에 있는 ", "@1에 있던 ", "@1에서 나온 ", "@1에 찍힌 ", "@1 의 "]) + rng.choice(KO_GO)
        elif r < 0.75:
            text = (rng.choice(["@1의 ", "@1 의 ", "@1에 있는 ", "@1에 있던 ", "@1에 나온 ", "@1에서 본 ", "@1 "]) if at else rng.choice(["", "이 ", "그 ", "같은 ", "특정 "])) + ko_subject(rng, who) + " " + rng.choice(KO_ELSE) + " " + rng.choice(KO_ELSE_V)
            if rng.random() < 0.6:
                text += " " + rng.choice(KO_DO)
        else:
            text = rng.choice(KO_SAME)
            if rng.random() < 0.4:
                text += " " + rng.choice(KO_DO)
        return text + rng.choice(KO_END), "same person"
    obj = rng.choice(["person"] * 6 + ["vehicle"] * 3 + ["car", "truck", "bus", "motorcycle", "bicycle"])
    word = rng.choice(KO_OBJ[obj])
    if kind == "find":
        r = rng.random()
        if r < 0.45:
            text = where + ko_subject(rng, word) + " " + rng.choice(KO_IS)
            if rng.random() < 0.5:
                text += " " + rng.choice(KO_DO)
        elif r < 0.85:
            text = (where if at else rng.choice(KO_WHERE)) + ko_subject(rng, word) + " " + rng.choice(KO_WHICH) + rng.choice(KO_VIEW)
            if rng.random() < 0.7:
                text += " " + rng.choice(KO_DO)
        else:
            text = where + word + rng.choice(["", " 좀", "을" if not ends_open(word) else "를"]) + " " + rng.choice(KO_DO)
        if obj == "person" and rng.random() < 0.1:
            text = where + rng.choice(["누가 있어", "누가 있는지", "누구 있어", "아무도 없어", "아무도 없는지", "누가 왔는지", "누가 지나가", "누가 보여", "누가 들어왔는지"])
    elif kind == "count":
        if obj == "person" and rng.random() < 0.35:
            text = where + rng.choice(KO_PEOPLE)
        else:
            text = where + ko_subject(rng, word) + " " + rng.choice(KO_COUNT)
        if rng.random() < 0.3:
            text += " " + rng.choice(KO_DO)
    else:
        time = rng.random() < 0.65
        how = rng.choice(KO_TIME) if time else rng.choice(KO_LONG)
        r = rng.random()
        if r < 0.5:
            text = where + how + rng.choice(KO_STAY) + " " + word + rng.choice(["", "이 있으면" if not ends_open(word) else "가 있으면", " 있으면", " 있는지", " 있어", "이 있는지" if not ends_open(word) else "가 있는지"]) + " " + rng.choice(KO_WATCH)
            plain = not time and how in ("", "계속 ")
        else:
            verb = rng.choice(KO_STAY_V if time else KO_STAY_V[:-2])
            text = where + rng.choice(["", "", "특정 ", "어떤 ", "한 "]) + ko_subject(rng, word) + " " + how + verb + " " + rng.choice(KO_WATCH)
            plain = not time and how in ("", "계속 ")
        # "a parked car" alone is a search, not a wait.
        if plain and re.search("서 있|앉아|주차|세워|정지|멈춰|있는 ", text):
            return korean(rng)
    return text + rng.choice(KO_END), kind + " " + obj


def english(rng):
    kind = rng.choice(["find", "find", "count", "loiter", "loiter", "same", "same", "none"])
    at = rng.random() < 0.35
    place = rng.choice([" at @1", " at @1", " on @1", " in @1", " in the @1", " near @1", " near the @1", " at the @1", " in front of @1", " from @1"]) if at else rng.choice(["", "", "", "", " now", " right now", " please", " currently", " on all cameras", " anywhere"])
    end = rng.choice(["", "", "", "?", ".", "!", " please"])
    lead = rng.choice(["", "", "", "", "please ", "can you ", "could you ", "hey, ", "ok, ", "i want to know ", "now "])
    if kind == "none":
        return rng.choice(["", "", "please "]) + rng.choice(EN_NONE) + (rng.choice([" on @1", " of @1", " at @1"]) if at else "") + end, "none"
    if kind == "same":
        return lead + rng.choice(EN_SAME_AT if at else EN_SAME) + end, "same person"
    obj = rng.choice(["person"] * 6 + ["vehicle"] * 2 + ["car"] * 3 + ["truck", "bus", "motorcycle", "bicycle"])
    word = rng.choice(EN_OBJ[obj])
    if kind == "find":
        return lead + rng.choice(EN_FIND).format(o=word) + place + end, "find " + obj
    if kind == "count":
        if obj == "person" and rng.random() < 0.25:
            return lead + rng.choice(EN_CROWD) + place + end, "count person"
        word = re.sub("^(a|any) ", "", word)
        return lead + rng.choice(EN_COUNT).format(o=word) + place + end, "count " + obj
    time = rng.random() < 0.65
    stay = rng.choice(EN_STAY)
    how = rng.choice(EN_TIME) if time else rng.choice(EN_LONG)
    if not time and how == "" and re.search("park|stop|stand|sit|there|wait|stay|remain", stay):
        how = "too long"
    s = " ".join(x for x in ([word, stay, how + place] if rng.random() < 0.6 else [word, stay + place, how]) if x)
    return lead + rng.choice(EN_WATCH).format(s=s) + end, "loiter " + obj


def squeeze(text):
    return re.sub(" +", " ", text).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_prefix")
    ap.add_argument("--train", type=int, default=60000)
    ap.add_argument("--val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    held = set()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "camera_requests.jsonl"), encoding="utf-8") as f:
        for line in f:
            held.add(re.sub("[^0-9a-z가-힣]", "", json.loads(line)["request"].lower()))
    rng = random.Random(args.seed)
    seen = set()
    for name, n in (("val", args.val), ("train", args.train)):
        with open("{}_{}.jsonl".format(args.out_prefix, name), "w", encoding="utf-8", newline="\n") as f:
            rows = 0
            while rows < n:
                text, answer = (korean if rng.random() < 0.55 else english)(rng)
                text = squeeze(text)
                key = re.sub("[^0-9a-z가-힣]", "", text)
                if key in held or (name == "train" and text in seen):
                    continue  # validation requests are not in the training file
                if name == "val":
                    seen.add(text)
                f.write(json.dumps({"task": answer, "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]}, ensure_ascii=False) + "\n")
                rows += 1
        print("{}_{}.jsonl: {} requests".format(args.out_prefix, name, n))


if __name__ == "__main__":
    main()
