## Constant-Blanks Model
This model implements a CTC model for predicting chord progressions from audio data, but the blank logit is fixed at 0.
Key data is either zero (for no chord) or a positive integer representing the chord's root note



The Billboard dataset includes some blank training examples at the start and end of songs (capturing silence), but in general there will
not be many examples of blanks. Hypothetically, our constant logit should keep the billboard training from making the blank logit too small so that
we can adapt during choco training.
