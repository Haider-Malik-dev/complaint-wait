# complaint-wait

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

You reported a broken street light to the city nine days ago and heard nothing. Is that normal, or has
it been forgotten? For complaints to New York's 311 service, this tool says how long one like yours
usually takes to be closed, how unusual the wait so far is, and what to expect from here.

```
$ complaintwait check "broken street light" --open-days 9 --borough queens
Street light condition (DOT) in Queens. 438 requests, July 2023 to June 2025.
Half are closed within 7 days, nine in ten within 8 months.
After 9 days, about 34 in 100 are still open: longer than usual, and still common.
From here, half are closed within another 48 days, nine in ten within another 19 months.
Closed means the city closed the ticket. It does not mean the problem was fixed.
```

So nine days of silence are common for a street light, and it may still take months. For no heating
they are not: fewer than 1 in 100 of those complaints are still open by then.

## Results

I drew the waiting times from 152,602 requests made from July 2023 to December 2024, as the records
stood on 1 January 2025, and then checked them on 52,089 requests made in the six months after that.
Each request gets two figures: half of those like it are closed within the first, nine in ten within
the second.

| Forecast | "Half" held for | "Nine in ten" held for | Typical miss | Brier score | Right order |
| --- | --- | --- | --- | --- | --- |
| One answer for everything | 51.0% | 91.4% | 9.5 hours | 0.142 | 50.0% |
| Per type, open requests ignored | 43.3% | 85.0% | 6.5 hours | 0.074 | 79.0% |
| Per type | 44.5% | 86.9% | 6.8 hours | 0.072 | 79.3% |
| **Per detail and borough** (used) | 45.2% | 86.0% | 5.6 hours | 0.068 | 81.6% |
| The same, drawn again every month | 46.1% | 86.9% | 5.5 hours | 0.067 | 81.7% |
| Gradient boosting | 47.8% | 87.0% | 4.9 hours | 0.066 | 82.4% |

The typical miss is the median gap between the "half" figure and the real wait. It is short because
nearly half of all complaints go to the police, who close most of them within hours. The Brier score
is the squared error of the chance of being closed within an hour, a day, a month and six other
lengths of time; lower is better. Right order is how often the request with the shorter figure is
closed first.

- **The figures are a little too short.** "Nine in ten" held for 86.0%. Police noise complaints and
  repairs in homes took longer in early 2025 than in the 18 months before.
- **Boosting is better, by little.** Its Brier score is 3% lower (0.0021, 95% interval 0.0017 to
  0.0025, resampling whole weeks). On the 2024 requests I used for choosing it was 3% lower too, and
  I settled on the curves then, before scoring anything from 2025. They need no live data on how
  busy an agency is, and anyone can check them by counting.
- **Boosting is not better at everything.** Its "nine in ten" figures cost 5.7 days on average
  against 4.7 for the curves (pinball loss, which punishes a figure that is too short nine times as
  hard as one that is too long).
- **Fresh curves are slightly better.** Drawn again on the first of each month from the records of
  that day, they lower the Brier score by 2% (0.0013, 95% interval 0.0010 to 0.0016), and "nine in
  ten" holds for 84.2% of police complaints instead of 82.8%. That is worth a `download --again` now
  and then, but "nine in ten" still holds for only 86.9% overall, and for helicopter noise "half"
  got worse, 4.1% instead of 17.1%.
- **Detail and borough help.** They lower the Brier score of one curve per type by 6% (0.0041, 95%
  interval 0.0030 to 0.0054).
- **Keeping a promise is not enough.** One answer for everything holds best, and tells a noise
  complaint and a dead tree the same thing.
- **3.3% of requests get no "nine in ten" figure**, because too many like them are never closed. They
  are left out of that column, not counted as right.

### When it is already open

This is the question the tool is for, so it is scored separately, on requests that were still open by
then.

| Open for | Requests | "Half from here" held for | "Nine in ten from here" held for | No "nine in ten" figure | Typical miss |
| --- | --- | --- | --- | --- | --- |
| 1 day | 20,608 | 49.6% | 87.9% | 9.3% | 3.6 days |
| 7 days | 8,825 | 46.1% | 85.7% | 19.4% | 15 days |
| 30 days | 4,596 | 48.0% | 84.5% | 33.7% | 43 days |

The shares come out close, and a single wait is still hard to predict: after a week, the "half"
figure is typically off by 15 days. After 30 days, one curve per type keeps "nine in ten" more often
(88.9%) than the finer curves do.

### By agency

| Agency | Requests | "Half" held for | "Nine in ten" held for | No "nine in ten" figure | Typical miss |
| --- | --- | --- | --- | --- | --- |
| NYPD: noise, parking | 24,354 | 38.6% | 82.8% | none | 55 minutes |
| HPD: heat, repairs in homes | 11,478 | 47.2% | 88.7% | none | 2.3 days |
| DSNY: rubbish, dirty streets | 4,853 | 54.4% | 90.1% | 0.8% | 21 hours |
| DOT: roads, street lights | 3,231 | 49.7% | 88.4% | 1.2% | 28 hours |
| DEP: water, sewers | 2,848 | 56.9% | 90.3% | 1.7% | 20 hours |
| DOB: buildings, elevators | 1,483 | 53.5% | 86.2% | 4.9% | 21 days |
| DPR: parks, trees | 1,463 | 58.0% | 85.4% | 59.7% | 37 days |
| DOHMH: rats, food | 1,256 | 67.4% | 92.6% | 25.0% | 26 hours |
| TLC: taxis | 499 | 44.7% | 82.7% | 13.2% | 37 days |
| EDC: helicopter noise | 310 | 17.1% | 83.6% | 64.5% | 259 days |
| DCWP: shops | 276 | 51.1% | 97.5% | 27.9% | 4.7 days |

Two agencies with 38 requests between them are only in [`reports/scores.json`](reports/scores.json).

### By type

![Stated and real waits for the ten most common complaints](reports/stated_and_real.png)

### Where it fails

- **When an agency changes pace.** For noise at home, the figures were 47 minutes and 3.9 hours. In
  early 2025 it took 94 minutes and 11.5 hours, so "half" held for 33% and "nine in ten" for 78%.
  Curves drawn from old requests cannot see that coming. Boosting is told how long recently closed
  requests took and follows part of the way. Without that its Brier score on late 2024 is 0.0674
  instead of 0.0661.
- **When tickets are closed in piles.** Of the helicopter noise complaints closed before 2025, 65%
  were closed on just five days. The usual "half" figure was 49 days, and in early 2025 it took 324.
  `check` warns about such kinds.
- **When the rule changes.** Complaints about restaurants used to wait for the next pile, 250 days
  for half of them. Those made in early 2025 were nearly all closed about 60 days after they were
  made.
- **Rare types.** With fewer than 50 requests to learn from, "nine in ten" held for 81.9% of 312
  requests, and a third got no such figure.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,plot]"

complaintwait download               # 32 MB in 24 parts, each counted against the server
complaintwait train
complaintwait check "no heating" --open-days 9 --borough bronx
complaintwait kinds "blocked drain"  # the city's own names for it
complaintwait clean                  # what the cleaning rules touched
complaintwait tune                   # the choice between 12 candidates, on 2024
complaintwait evaluate               # the tables above
complaintwait figure
pytest                               # invented requests, no download
```

`check` and `kinds` take the words you would use yourself: roaches are "pests" to the city, and a
missed garbage pickup is a "missed collection". If no kind of complaint has all your words, the one
with the most of them is used and the rest are named:

```
$ complaintwait check "my street has a huge pothole" --open-days 2
No kind of complaint has all your words. Left out: huge.
Street condition, pothole (DOT). 2,239 requests, July 2023 to June 2025.
Half are closed within 23 hours, nine in ten within 6 days.
After 2 days, about 25 in 100 are still open: longer than usual, and still common.
From here, half are closed within another 3 days. The rest can take far longer.
Closed means the city closed the ticket. It does not mean the problem was fixed.
```

To bring the figures up to date, fetch every month again and draw the curves anew:

```bash
complaintwait download --last 2026-12 --again
complaintwait train
```

All months have to show the city on the same day. Adding newer ones to an old download is refused,
because requests made after its day would be left out without a word.

`tune` takes about seven minutes and `evaluate` up to five on an old laptop (Intel Core i5-4300M, no
GPU). The portal changes old records now and then, so a later download gives slightly different
numbers. Mine is from 30 December 2026.

## How it works

| Module | Responsibility |
| --- | --- |
| `data.py` | Download, count, clean |
| `snapshot.py` | The table as it stood on a given day, and how busy each agency was |
| `curves.py` | Kaplan-Meier curves in numpy, with a wider group for rare kinds |
| `hazard.py` | Gradient boosting on the chance to be closed in the next stretch of time |
| `evaluate.py` | Fit on the past, choose on late 2024, score on early 2025 |
| `kinds.py`, `answer.py` | From everyday words to the city's names, and back to plain sentences |

- **Open requests count.** 6,552 requests in the training data were still open. Leaving them out
  keeps the quick ones and makes every wait look shorter. A Kaplan-Meier curve counts each of them as
  waiting up to that day, and no further.
- **Nothing from the future gets in.** On 1 January 2025 nobody knew when an open request would be
  closed, so a later closing date is hidden. The tests rewrite everything that happens after the
  cut-off and check that the training table, the busyness figures and the forecasts stay the same.
- **Only what is known when the complaint is made** goes in: agency, type, detail, place, borough,
  channel, time, and for the boosted model what the agency received and closed in the weeks before.
- **Rare kinds borrow.** With fewer than 20 requests for a detail in a borough, the curve for the
  detail is used, then the type in the borough, the type, the agency. Ten requests scored slightly
  better in the choice on 2024 (0.0675 against 0.0679), but then "nine in ten" hangs on one request.

### Cleaning

207,831 rows downloaded, 204,691 used. `complaintwait clean` prints this list.

| Rule | Rows |
| --- | --- |
| Left out: the homeless services agency (DHS), because half of its requests are closed without a date | 3,078 |
| Left out: closed before it was made, by up to 283 days, mostly for street lights | 62 |
| Clock change in November makes a short wait negative: set to zero | 4 |
| Closing date without a time: counted as the end of that day. The buildings agency never records a time | 7,462 |
| Closed in the second it was made: kept, since the city did close it then | 2,887 |
| Still open on the day of the download: kept, as waiting | 2,324 |

The city's `status` column is not used. It shows today's state, without saying since when.

## Limits

- New York only. Another city closes tickets in its own way.
- Closed is not fixed. A ticket can be closed because an inspector found nothing, could not get in,
  or passed it on.
- Type, agency and closing date are read as they are today. If a ticket was reopened or moved, the
  earlier state is lost.
- The sample is about 3% of all requests, picked by the last two digits of the request number. A kind
  needs 20 requests in the sample to get a figure of its own, so about 670 in the whole city over the
  two years.
- The figures follow a change of pace only when you download the months again and train, and then
  only in part: new requests are added to 18 months or more of old ones, which count the same.

## Data

[311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9),
NYC Open Data, requests made from July 2023 to June 2025, cleaned as described above. The
[portal](https://www.nyc.gov/opendata/get-started/FAQs) puts no restrictions on the use of its data,
and the city gives [no warranty](https://cityofnewyork.github.io/opendatatsm/publicpolicies.html)
that it is complete or accurate. The data is not part of this repo, and the city has no part in this
project.

## License

MIT
