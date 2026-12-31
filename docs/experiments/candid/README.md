# Can the tool tell a candid photo from a bad one?

**Outcome: yes, for photos the analysis had set aside.** That is in the tool now. Five other
ideas for the order of the picks did not beat what was there, and were left out.

## What the words mean here

A photo is *candid* when its main people are not posing. Looking away, laughing with closed
eyes, moving and loose framing are fine. A photo is *bad* when the shutter caught the wrong
instant (half-shut eyes, a mouth twisted mid-word, a grimace, nothing happening) or the main
face is lost in blur. A posed photo can be bad too, and in a group every face counts.

PortraitAes, the local vision model behind the second look, marks each photo from 1 to 5 on
three questions (`src/culler/ai/prompts/candid.txt`): is it candid, does it show something real
("alive"), was the timing wrong.

## What the photographer keeps

- Candid or posed hardly matters: on seven older shoots 24% of the more candid photos were kept
  and 28% of the more posed ones, among those the second look had marked.
- Timing matters: on five newer shoots a keep had the better timing mark than a reject 73% of the time.
- The candid mark is shaky. It agreed with where the eyes look (MediaPipe) on 3 of 5 newer
  shoots, and 4 were asked for beforehand. The tool therefore does not use it.

## Photos set aside by mistake

A photo set aside comes back when "alive" is at least 3 above "bad timing". The limit was found
on the five newer shoots, then checked on seven older ones:

| | Photos | Keeps |
| :--- | :---: | :---: |
| Come back | 36 | 6 (17%) |
| Stay aside | 121 | 3 (2%) |

Beforehand two things were asked for: a clear difference between the groups (one-sided Fisher
p = 0.005) and photos that come back being kept at least as often as others of their shoot. That
second one is level, 6 against 6.04 expected, so read strictly it is missed by a hair. The last
condition was that the finished tool must lose nothing:

| | Before | After |
| :--- | :---: | :---: |
| Newer shoots, 112 picks: keeps, rejects | 56, 12 | 57, 11 |
| Newer shoots, good pile: keeps, rejects | 66, 29 | 68, 29 |
| Newer shoots, keeps still set aside | 6 | 1 |
| Older shoots, keeps in 10, 20, 40 picks | 36, 58, 102 | 36, 58, 103 |

The newer shoots are where the limit was found, so their numbers flatter it. On the older shoots
16 of the 36 photos that came back landed in the good pile, 4 of them keeps.

## Ideas for the order of the picks that did not help

Rules were fixed before each test. Newer shoots, 112 picks, keeps and rejects; older shoots, keeps
at 10, 20 and 40 picks together. The checklist weights were learned on the older shoots, which
flatters today's tool there.

| Idea | Newer | Older |
| :--- | :---: | :---: |
| Today's tool | 56, 12 | 193 |
| SigLIP 2 on the people and the faces | 55, 12 | 190 |
| "Alive" minus "bad timing" | 55, 12 | 189 |
| The model's inner description of the photo | 55, 15 | 192 |
| Taking away the lower scores candid photos get | 55, 12 | 202 |

The last one, measured with the rescue above already in (today's tool then has 57, 11 and 193):

| Judging each face on its own, the lowest one counts | Newer, picks | Newer, good pile | Older |
| :--- | :---: | :---: | :---: |
| Without | 57, 11 | 68, 29 | 193 |
| Faces cut from the full-size photos | 57, 10 | 72, 26 | 200 |
| Faces cut from the previews the tool has | 54, 11 | 67, 26 | not run |

It is what the photographer looks at in a group, and the full-size version looked good. But the
two versions largely agree about the faces (rank correlation about 0.8 on three of five shoots) and still end up
this far apart, so the gain may be luck. A new shoot of 368 photos, sorted before anyone saw the picks,
settled it: 37 of 65 keeps and 14 of 63 rejects in the good pile with and without it. It is left out. The
checklist's mark for the worst-looking face, which already
counts most, does this job from the whole photo. For groups of three or more it is weak on the
older shoots (it prefers a keep 56 to 58% of the time, 50% being luck).

## Photos from behind

The photographer keeps a photo from behind when it looks meant that way: a pose, or a singer seen
from behind on stage. The model finds photos from behind and marked each for "on purpose" and "strong
scene". On 33 such photos of the newer shoots the marks agreed with the photographer (a keep scored higher than a
reject 74% of the time). On 178 of the older shoots they did not (54%, shuffled marks did as well 21%
of the time), so they are not used.

Today's order does place these photos too low: 22 of 64 kept ones are in the good pile, against 256 of
473 other keeps. Raising all of them to the level of the others was tried on the older shoots and cost
keeps (good pile 280 against 288, picks 181 against 193), because more photos came up that were not kept.

Later the photographer gave 13 clear answers on back views of a college event with singers. With the
other clear yes and no answers (25 and 32 in all) the marks do agree with the photographer: a yes scores
higher than a no 79% of the time. They tell good from bad, but hardly good from passed over. In the order
they still did not help. On six newer shoots 194 picks held 76 keeps instead of 78, and the good pile 101
instead of 102, with as many rejects. Of the back views that were kept, few reach the second look at all.
Bringing the best marked ones up from the whole shoot changed nothing on the new shoot (37 keeps, 12
rejects instead of 14) and would cost about five more minutes for 400 photos.
