# Praneeth's script

Actions are in *[brackets]*.

## 1. Problem statement
*[Screen: "No fire loaded"]*

It is night. A forest fire has been burning for three hours, and you have six crews. Send them to the wrong slope and the fire walks past them, or worse, over them.

And you cannot see the fire properly. The drone feed keeps cutting out. A ground sensor repeats the same reading. The satellite pass is late. The wind has just turned.

Most fire models assume clean, complete, on-time data. A real fire gives you none of that. That gap is the problem we took on: The Blackout.

## 2. Our solution
Fireline turns broken data into a decision. It answers three questions: what is burning now, what will catch in the next 30 and 60 minutes, and where each crew should go. It runs on one laptop with no internet, and it never acts without a person.

## 3. Our approach
**No data from the future.** Every reading carries two times: when the sensor saw it, and when it reached us. We filter on arrival time, so the model never learns from a message that had not landed yet. This is called preventing data leakage.

**Physics plus machine learning.** A physics model spreads fire to the eight neighbouring squares using wind, slope, fuel and moisture. Its answer becomes one of the inputs to our machine learning ensemble. Physics needs no training. The ensemble learns where physics goes wrong.

**An ensemble, not one giant model.** We had one fire with known answers, so a big deep network would memorise it. LightGBM has 50 percent of the vote, a neural network 30 and ExtraTrees 20. Isotonic calibration corrects the percentages, and a U-Net re-orders the riskiest squares by looking at the map as a picture.

**Built to fail safely.** Hard rules block impossible answers, such as fire on bare rock. If the fire looks unlike anything seen before, a sensor tracker takes over. If the models cannot load, physics still answers.

*[Hand over: "Niranjan will now take you through the pipeline."]*

## 4. Demo
*[Back to the browser. Click **Watch the example**]*

This is a simulated fire on a grid of 64 by 64 squares, one hectare each. Orange is burning, grey is burnt, purple is what could catch within the hour, and the blue lines are crew routes. These four numbers are the whole briefing.

*[Change time to **5 h 00**, then **9 h 00**]*

Watch the front move. At each step the forecast uses only what had arrived by then.

*[Click a purple square]*

Every square explains itself: ground, height, probability of catching fire, the last sensor reading and the assigned crew. If there is no reading, it says so. No data is never treated as no fire.

*[Click **Top risk**, then **Crew plan**]*

A commander cannot study four thousand squares, so we rank the top twenty. The crew planner checks who can arrive in time, how much they can cover and whether they need rest, and never counts the same square twice.

*[Click **Use my own files**, select all 15 files in `data\raw\all_together`, click **Upload and run**]*

Now a live run on uploaded files: sensors, weather, land and crews. Watch it work, about half a minute, entirely on this laptop.

*[When finished, scroll the summary, then click **Open fire map**]*

It reports what it read, which models ran and every assumption it made. These pictures carry no timestamp, so it tells us earlier forecasts do not use them.

## 5. Close
On our one test fire, which we also used for tuning, the model scored 0.45 PR-AUC at finding burning squares, against 0.38 for physics alone. PR-AUC measures how well the truly burning squares are ranked above the rest. We then removed half the data, repeated much of it and made some of it random. It still scored 0.40.

For new fire 30 minutes ahead, physics alone is still slightly better, and we would rather tell you that.

A firefighter does not need a perfect model. They need a clear map, fast, that is honest about what it does not know. That is Fireline. Thank you.
