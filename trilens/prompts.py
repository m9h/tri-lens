"""Prompts spanning clearly distinct semantic fields.

Topic separation is a design requirement, not decoration: the mismatch null pairs readouts
across prompts, so if prompts share subject matter the null inherits real overlap and the
comparison loses its teeth.
"""
PROMPTS = [
 "The volcano erupted, sending ash across the valley and burying the",
 "She took out a thirty-year mortgage at a fixed interest rate from the",
 "The bowler ran in and took the last wicket of the innings, ending the",
 "The soprano's aria in the second act of the opera brought the audience to",
 "Meltwater carved a crevasse through the glacier as the ice sheet slowly",
 "The sonnet's closing couplet reverses the metaphor established in the opening",
 "The lizard basked on the warm rock, its scales catching the desert",
 "He kneaded the dough and left it to prove near the warm oven until the",
 "The spacecraft entered orbit around Jupiter and began transmitting images of its",
 "The judge instructed the jury to disregard the witness testimony about the",
 "Mitochondria generate ATP through oxidative phosphorylation across the inner",
 "The trumpet section came in behind the drummer's brushed snare during the jazz",
 "Tectonic plates grinding along the fault line released the accumulated seismic",
 "She sequenced the bacterial genome and identified the antibiotic resistance",
 "The chess grandmaster sacrificed a bishop to open the king's side of the",
 "Inflation eroded household purchasing power faster than wages rose across the",
 "The surgeon clamped the artery and called for suction before completing the",
 "Monsoon rains flooded the rice paddies weeks earlier than the farmers had",
 "The compiler emitted a type error because the function returned a nullable",
 "Neurons in the visual cortex responded selectively to edges of a particular",
 "The submarine dived below the thermocline to avoid detection by surface",
 "Renaissance painters used linear perspective to give the fresco an illusion of",
 "The vaccine trial was halted after the independent safety board reviewed the",
 "Migrating geese navigate using magnetic fields and landmarks along the flyway to",
 "The blast furnace reduced the iron ore to pig iron at temperatures exceeding",
 "Coral bleaching spread across the reef as ocean temperatures remained above",
 "The archaeologist dated the pottery shards using stratigraphy and radiocarbon",
 "He tuned the guitar's sixth string down two semitones for the open tuning the",
 "The satellite's solar panels failed to deploy, leaving the probe without",
 "Sourdough fermentation depends on wild yeast and lactic acid bacteria in the",
 "The treaty's ratification required a two-thirds majority in the upper",
 "Quantum entanglement means measuring one particle instantaneously determines the",
]
