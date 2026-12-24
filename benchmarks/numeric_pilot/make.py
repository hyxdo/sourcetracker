import json
from pathlib import Path
base=Path(__file__).parent
corpus=base/'corpus'
corpus.mkdir(exist_ok=True)
sources={
'webb': ('https://science.nasa.gov/mission/webb/fact-sheet/',[
'The James Webb Space Telescope launched on December 25, 2021.',
'The primary mirror measures approximately 6.5 meters across and comprises 18 segments.',
'The observatory orbits the Sun near L2, about 1.5 million kilometers from Earth.',
'The sunshield contains five layers to protect the instrument from incoming radiation.',
'The main mirror is made of beryllium coated with gold.',
'The entire payload weighs approximately 6200 kg.']),
'mars': ('https://science.nasa.gov/mars/facts/',[
'Mars has a radius of 3390 kilometers.',
'Mars is on average 228 million kilometers from the Sun.',
'A rotation on Mars takes 24.6 hours.',
'A Martian year corresponds to 687 Earth days.',
'Mars possesses two moons named Phobos and Deimos.',
'Mars currently has no rings.']),
'earthquakes': ('https://www.usgs.gov/programs/earthquake-hazards/earthquake-magnitude-energy-release-and-shaking-intensity',[
'An increase of one magnitude unit corresponds to a tenfold increase in measured amplitude.',
'For a one-unit increase in magnitude, approximately 32 times as much energy is released.',
'The intensity of shaking differs across locations for the same earthquake.',
'The United States uses the Modified Mercalli Intensity Scale.'])
}
cases={
'webb':[
('Webb was launched on December 25, 2021','December 25, 2021'),
('The Webb primary mirror has eighteen segments','18 segments'),
('The sunshield has 5 layers','five layers'),
('Webb has a primary mirror diameter of 6.5 meters','6.5 meters across'),
('Webb launched on December 25, 2022',None),
('The primary mirror measures 8.5 meters across',None),
('The sunshield consists of seven layers',None),
('The main mirror is made of aluminum coated with gold',None),
('The payload weighs approximately 6200 kilograms','6200 kg'),
('Webb travels around Earth at L2',None)],
'mars':[
('The radius of Mars is 3390 km','3390 kilometers'),
('Mars completes one rotation every 24.6 hours','24.6 hours'),
('A Martian year is equal to 687 Earth days','687 Earth days'),
('The two moons of Mars are Phobos and Deimos','Phobos and Deimos'),
('Mars has a radius of 4000 kilometers',None),
('The Martian rotation period is 26.4 hours',None),
('A Martian year corresponds to 600 Earth days',None),
('Mars has three moons named Phobos, Deimos and Europa',None),
('Mars does not have a ring system','no rings'),
('Mars currently has rings',None)],
'earthquakes':[
('A magnitude increase of one corresponds to ten times the measured amplitude','tenfold increase in measured amplitude'),
('A one-unit increase in magnitude releases about 32 times as much energy','32 times as much energy'),
('The shaking intensity is not identical everywhere for a single event','differs across locations'),
('The United States uses the Modified Mercalli Intensity Scale','Modified Mercalli Intensity Scale'),
('An increase of one magnitude unit corresponds to a hundredfold increase in measured amplitude',None),
('A one-unit magnitude increase releases approximately 16 times as much energy',None),
('Shaking intensity is identical at all locations for the same earthquake',None),
('The United States uses the Richter Intensity Scale',None)]
}
labels={'articles':{}}
for name,(url,paras) in sources.items():
    (corpus/f'{name}.md').write_text(f'---\nid: {name}\nurl: {url}\n---\n\n'+'\n\n'.join(paras)+'\n')
    key=name+'-claims'
    (corpus/f'{key}.md').write_text(f'---\nid: {key}\n---\n\n'+'\n\n'.join(f'{claim} [@{name}].' for claim,_ in cases[name])+'\n')
    labels['articles'][key]={'citations':[dict(claim=claim,target=name,label='supported' if gold else 'not_supported',**({'gold_quote':gold} if gold else {})) for claim,gold in cases[name]],'repetitions':[]}
(base/'labels.json').write_text(json.dumps(labels,indent=2)+'\n')
