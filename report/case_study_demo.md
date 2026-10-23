# Case study — frozen checkpoint

Ten multi-aspect MAMS test reviews (Apache-2.0), run through the
condition-2 template with the untouched general sentiment checkpoint.
The frozen model gets **15/30 aspects** right; the
fine-tuned model's table is regenerated with
`uv run --no-sync python -m src.eval.demo --checkpoint results/checkpoints/mams-seed0 --out results/demo.jsonl`.

| # | Review | Aspect (gold → predicted) | Correct |
|---|---|---|---|
| 1 | The food was served promptly but the meal wasn't rushed - we had plenty of time to enjoy the appetizers and our entrees as well as sit and chat while finishing up our drinks even after we paid. | **food** (neutral → positive) ✗<br>**served** (positive → positive)<br>**appetizers** (positive → positive) | 2/3 |
| 2 | When I got home, there was a message on the machine because the owner realized that our waitress forgot to charge us for our wine. | **owner** (neutral → neutral)<br>**waitress** (negative → neutral) ✗<br>**wine** (neutral → neutral) | 2/3 |
| 3 | It's sad that everything about this place was great (even the service and decor) except for the steak. | **service** (positive → negative) ✗<br>**decor** (positive → negative) ✗<br>**steak** (negative → negative) | 1/3 |
| 4 | One of our diners didn't like her fish and both the waitress and the manager insisted on replacing it. | **fish** (negative → negative)<br>**waitress** (neutral → negative) ✗<br>**manager** (neutral → negative) ✗ | 1/3 |
| 5 | I planned a holiday dinner at Kurio and we ended up waiting two hours for the appetizers. | **holiday dinner** (neutral → neutral)<br>**waiting** (negative → neutral) ✗<br>**appetizers** (neutral → neutral) | 2/3 |
| 6 | Amazing crust (and I hate pizza crust typically), great cheese, sauce isn't too sugary. | **pizza crust** (negative → positive) ✗<br>**cheese** (positive → positive)<br>**sauce** (positive → positive) | 2/3 |
| 7 | While the service and setting were average, the food was excellent. | **service** (negative → positive) ✗<br>**setting** (negative → positive) ✗<br>**food** (positive → positive) | 1/3 |
| 8 | Great value for the price-- lunch is an even better value, with entree and appetizer for between $8-10 or so. | **price** (positive → positive)<br>**lunch** (positive → positive)<br>**appetizer** (neutral → positive) ✗ | 2/3 |
| 9 | Right after we finished the main course (the organic chicken was dry), but before we finish drinking the wine the check was placed on the table, and the waitress came back and picked it up three times. | **organic chicken** (negative → neutral) ✗<br>**wine** (neutral → neutral)<br>**waitress** (negative → neutral) ✗ | 1/3 |
| 10 | The atmosphere was warm, sexy, and very romantic but the lighting wasn't good for reading the menu. | **atmosphere** (positive → negative) ✗<br>**lighting** (negative → negative)<br>**menu** (neutral → negative) ✗ | 1/3 |

The errors are systematic rather than random: the frozen model tends to
assign the polarity of the dominant clause to every aspect (review 3),
cannot represent neutral aspects (review 9), and is misled by negation
and contrast (reviews 6, 7, 10). This is the qualitative counterpart of
the 0.0 / 0.024 all-aspects-correct rates in `results/before.jsonl`.
