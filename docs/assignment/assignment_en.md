# Machine Learning Researcher for Advertising Systems — Hiring Assignment

> English working translation of `Doma__ci___u__loha.pdf` (Czech original text: `assignment_cs.md`).
> The translation is deliberately **literal**: wording, numbering and any ambiguities or possible
> mistakes of the original are preserved, not fixed. The PDF is the source of truth.
> Translator notes are at the end; they mark places where the Czech allows more than one reading.

Thank you for applying for the position of researcher in advertising systems. We have prepared
practical tasks for you that reflect part of the nature of our work.

## Instructions

- Use Python and its libraries to solve the task.
- We are not after an exhaustive list of all possible solutions, but rather the choice of a suitable
  technology and approach. We estimate the required time at one to two afternoons.
- Some tasks have more than one solution. Try to choose the one you find most appropriate and
  comment on your choice.
- If anything is unclear, contact the HR specialist who is communicating with you.
- The output should contain:
  - a zip file containing an ipynb file with commented source code.
- Please send the output within 14 days to the e-mail of the HR specialist who is communicating
  with you.

A discussion of your solution will be part of the interview. A completed and submitted solution is
a condition for continuing in the hiring process.

We hope you enjoy solving the tasks. :)

## Part 1 - auctions

Load the file “bids_train.csv”. The data contain records of past auctions. The seller offered
advertising space to the auction participants. Three participants (bidders) A, B and C competed in
these auctions, but not all of them have to take part in every auction. The values in the table are
the bids of the given participant in the given auction. The auction is of the second-price type;
this means that the auction is won by the participant with the highest bid, who pays the second
highest bid.

1. Compute the win percentages for each participant. I.e. the number of auctions won by participant
   A divided by the total number of auctions, etc.
2. For each auction, determine the price the winner had to pay.
3. What is the seller's total revenue from all auctions?
4. Let us say that from the seller's point of view the prices are random variables. Try to estimate
   which probability distribution the prices follow.
5. Which participant has the highest willingness to pay and which, on the contrary, the lowest?
6. Show the evolution of the price over time (i.e. the price the winner had to pay in each auction).

## Part 2 - online auctions

In internet advertising auctions, the auction participants are advertisers, the auctioned object is
advertising space, and the seller is the owner of the advertising space (for example Seznam.cz).
Advertisers compete for their ad to be displayed in the advertising space, and they pay only when
their ad is displayed and a visitor of the web page clicks on it. Therefore, in online auctions the
winner is determined not only by the bid price, but by the product of the bid price and the
estimated click probability.

Load the file “features_train.csv”, which contains historical data on model-estimated click
probabilities and on the factors that influence this probability. The column “click” says whether
the given ad received a click or not. For candidates who lost the auction it is automatically 0.
The winner of the auction is then displayed in the advertising space, but even so it gets a click
only with a certain probability.

1. Using data analysis, try to uncover and interpret what factors 1 and 2 capture.
2. Join these data with the bid data. For each auction and each participant compute
   online bid = bid price (“bid”) * estimated click probability (“prob”).
3. Determine the winner of each auction, this time by the online bid. Compute in what percentage of
   cases each bidder won. How did these proportions change compared with the previous case, where
   we considered only the bid price? What can cause the difference?
4. In online auctions, the price the auction winner has to pay is computed by the following rule:

   p.p. = estimated click probability
   final price per click = p.p. of the second-ranked divided by p.p. of the first-ranked, times the
   bid price of the second-ranked

   The winner pays this price only if it also got the click. You may notice that the final price does
   not depend on the bid price of the given advertiser.
5. Compute the total revenue from the auction.

## Part 3 - model

At certain stages of a project, researchers may be tasked with building a model that addresses
some product need. The researcher must be able to define, train, evaluate and apply such a model.

Using the data from the file “features_train.csv”:

1. Formulate and estimate your own model that will predict the probability that a web page visitor
   clicks on the ad (note: the target variable for this model is the column “click”; the column
   “prob” contains an estimate by another model). Report information about the model. What error
   can be expected from the model when deployed to production?
2. Load the files “bids_test.csv” and “features_test.csv”, which contain similar data, but this time
   without the estimated click probabilities.
   1. Use the model estimated in point 1 to predict the click probability.
   2. What is the expected total revenue from these auctions?

---

## Translator notes (for review)

Places where the Czech wording allows more than one reading. These notes are about **language
only**; questions about the data and method belong in `docs/review_log.md`.

| # | Location | Czech | Note |
|---|----------|-------|------|
| T1 | Part 1.1 | „procenta výher … děleno celkový počet aukcí“ | Defined explicitly as wins / **all** auctions, not wins / auctions the bidder took part in. Translated literally. |
| T2 | Part 1.5 | „ochotu platit“ | Standard economics term *willingness to pay*; the text doesn't say how to measure it (bid vs. price paid). |
| T3 | Part 2 intro | „násobku“ | Literally "multiple"; in context it means the **product** bid × probability. |
| T4 | Part 2.4 | „p.p.“ | Czech abbreviation of *pravděpodobnost prokliku* (click probability). Kept as "p.p." to match the original; in English it's commonly called pCTR. |
| T5 | Part 2.4 | „druhého v pořadí / prvního v pořadí“ | "Second / first in the ranking", where the ranking is presumably by online bid (Part 2.3). The text doesn't say so explicitly. |
| T6 | Part 2.5 | „z aukce“ | Grammatically singular ("from the auction"); it most likely means the total over all auctions. |
| T7 | Part 3.2 | „bez odhadnutých pravděpodobností prokliku“ | Says the test data lack estimated probabilities (column `prob`). The text says nothing about the `click` column. |
| T8 | Part 3.2.2 | „očekávaný celkový výnos“ | *Expected* total revenue, i.e. an expectation under the predicted probabilities, as opposed to *realized* revenue. |

## Glossary (CZ ↔ EN), for the final translation to Czech

| English | Czech (as used in the assignment) |
|---------|-----------------------------------|
| auction | aukce |
| bidder / participant | účastník (bidder) / nabízející |
| bid / bid price | nabídka (bid) / nabízená cena |
| second-price auction | aukce typu second-price |
| winner | výherce |
| price paid | cena, kterou musel výherce zaplatit |
| seller | prodejce |
| revenue | výnos |
| win percentage | procenta výher |
| willingness to pay | ochota platit |
| probability distribution | rozdělení pravděpodobnosti |
| advertiser | inzerent |
| advertising space | reklamní prostor |
| click | klik / proklik |
| click probability (p.p., pCTR) | (odhadnutá) pravděpodobnost prokliku (p.p.) |
| online bid | online bid |
| final price per click | konečná cena za proklik |
| factor / feature | faktor |
| target variable | target variable (cílová proměnná) |
| deploy to production | nasazení do produkce |
| expected total revenue | očekávaný celkový výnos |
