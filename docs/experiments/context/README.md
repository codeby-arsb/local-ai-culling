# Do distractions and subject visibility help pick photos?

**Outcome: no. Not added to the tool.** SAM 3 found people, faces, bins, vehicles, poles and
signs in five shoots (1,248 photos). It found them well, but counting them did not reliably
bring the picks closer to what the photographer kept.

| Shoots | Role | Keeps in 20 picks each, today | With distractions |
| :--- | :--- | :---: | :---: |
| Travel (423 of 1,307 photos), teachers' show | first look | 16 of 40 | 20 of 40 |
| Portraits, students' show, inauguration | confirmation, rule fixed beforehand | 27 of 60 | 22 of 60 |
| All five | | 43 of 100 | 42 of 100 |

- The first two shoots looked convincing: random numbers did as well only about 1% of the time.
  Several versions had been compared there, and the gain did not repeat on new shoots.
- Subject numbers (size, sharpness, visible face, position) did not help on the first two
  shoots, so they were not part of the confirmation.
- Neither helped to choose between similar frames.
- It took about 4 to 6 seconds per photo on an M5 MacBook Air, and this build runs on Apple chips only.

`detect.py` finds things, `features.py` turns them into numbers, `evaluate.py` is the first
look and `confirm.py` the confirmation. mlx-vlm 0.8.6 with transformers 5 sends SAM 3 broken
word codes, so almost nothing is found; `detect.py` reads the word list directly instead.
