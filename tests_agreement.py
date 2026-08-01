"""Self-test the agreement metric: it must detect real shared content AND report ~zero
when the readouts are independent. A metric that can't fail its own null is useless."""
import random
from trilens.agreement import overlap, matched_vs_mismatched, norm_words

random.seed(0)
TOPICS = {
 "volcano": "volcano eruption lava magma ash crater",
 "banking": "bank loan mortgage interest credit deposit",
 "cricket": "cricket batsman bowler wicket innings over",
 "opera":   "opera aria soprano libretto orchestra tenor",
 "glacier": "glacier ice moraine crevasse meltwater alpine",
 "poetry":  "poem stanza rhyme metaphor verse sonnet",
 "reptile": "lizard snake scales reptile venom basking",
 "bakery":  "bread dough yeast oven pastry flour",
}
names=list(TOPICS)

# CASE 1 -- both readouts genuinely describe the same topic (should show clear excess)
real=[]
for t in names:
    ws=TOPICS[t].split()
    real.append({"jlens":" ".join(random.sample(ws,4)),
                 "nla":f"This vector relates to {t}: text about {' and '.join(random.sample(ws,3))}."})
# CASE 2 -- readouts are fluent but independent (should show ~zero excess)
fake=[]
for i,t in enumerate(names):
    other=names[(i+3)%len(names)]
    fake.append({"jlens":" ".join(random.sample(TOPICS[t].split(),4)),
                 "nla":f"This vector relates to {other}: text about {' and '.join(random.sample(TOPICS[other].split(),3))}."})

for label,items in (("SHARED content",real),("INDEPENDENT readouts",fake)):
    r=matched_vs_mismatched(items,"jlens","nla",shift=3)
    print(f"{label:22s} matched {r['matched']:.3f}  mismatched {r['mismatched']:.3f}  "
          f"excess {r['excess']:+.3f}  z {'n/a (degenerate null)' if r['z_vs_null'] is None else format(r['z_vs_null'],'+.2f')}  "
          f"frac>own-null {r['frac_items_above_own_null']:.2f}")
print("\nsanity: norm_words de-plurals ->", sorted(norm_words("Volcanoes erupt; the volcano ashes")))
print("overlap(identical)=",round(overlap("lava magma ash","lava magma ash"),3),
      " overlap(disjoint)=",round(overlap("lava magma","opera aria"),3))
