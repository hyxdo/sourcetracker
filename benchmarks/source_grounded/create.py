from pathlib import Path
import json
root=Path(__file__).parent
corpus=root/'corpus'
corpus.mkdir(exist_ok=True)
sources={
'nasa-release':('NASA 2024 temperature press release','https://www.nasa.gov/news-release/temperatures-rising-nasa-confirms-2024-warmest-year-on-record/', '2025-01-10', [
'NASA reported that 2024 set a new record for annual global surface temperature.',
'The 2024 global temperature anomaly was 1.28 degrees Celsius relative to the 1951 to 1980 baseline.',
'NASA estimates the 2024 temperature was 1.47 degrees Celsius higher than the average for 1850 to 1900.',
'NASA combines weather station surface air readings with ocean temperature measurements from ships and buoys.']),
'nasa-svs':('NASA Scientific Visualization Studio 2024 temperature summary','https://science.nasa.gov/svs/2024-is-the-warmest-year-on-record-101/', '2025-01-10', [
'NASA scientists concluded that the mean surface temperature of Earth set a record in 2024.',
'The anomaly in 2024 compared with the reference period from 1951 to 1980 was approximately 1.28 degrees Celsius.',
'The estimated global average temperature increase compared with 1850 to 1900 was 1.47 degrees Celsius.']),
'usgs-mission':('USGS Landsat 9 mission','https://www.usgs.gov/landsat-missions/landsat-9',None,[
'Landsat 9 lifted off from Vandenberg Space Force Base in California on September 27, 2021.',
'The spacecraft has an Operational Land Imager and a Thermal Infrared Sensor.',
'The satellite circles Earth once every 99 minutes and has a repeat cycle of 16 days.',
'USGS manages the ground system, operations, processing, archive and distribution after NASA completes orbital checkout.']),
'usgs-orbit':('USGS Landsat 9 orbital checkout report','https://www.usgs.gov/news/landsat-9-reaches-orbit-makes-ground-contact-continue-legacy','2021-10-01',[
'The satellite separated from the Atlas V rocket and contacted a ground station in Svalbard, Norway, approximately 80 minutes later.',
'NASA was testing spacecraft systems and expected to turn the satellite over to USGS after roughly 100 days.',
'Landsat 9 and Landsat 8 together maintain an eight-day repeat imaging cycle.']),
'nasa-indicator':('NASA global temperature indicator','https://science.nasa.gov/earth/explore/earth-indicators/global-temperature/',None,[
'The hottest year recorded since 1880 remains 2024.',
'The 2025 global temperature was 1.19 degrees Celsius above the 1951 to 1980 reference average.',
'NASA collects observations from more than 25000 meteorological stations, along with ship and buoy measurements and Antarctic stations.'])
}
for k,(title,url,date,paras) in sources.items():
    metadata=f'---\nid: {k}\ntitle: {title}\nurl: {url}\n'+(f'published: {date}\n' if date else '')+'---\n\n'
    (corpus/f'{k}.md').write_text(metadata+'\n\n'.join(paras)+'\n')
# Claims are independently constructed from the source summaries. Incorrect links
# are deliberately injected controls, NOT claims that the original publishers made.
cases=[
('climate-claims','NASA reported that 2024 was the warmest year in the instrumental record','nasa-release','supported','2024 set a new record for annual global surface temperature'),
('climate-claims','The 2024 temperature exceeded the 1951 to 1980 average by 1.28 degrees Celsius','nasa-svs','supported','approximately 1.28 degrees Celsius'),
('climate-claims','The 2024 global mean was 1.47 degrees Celsius above the mid-nineteenth-century average','nasa-release','supported','1.47 degrees Celsius higher than the average for 1850 to 1900'),
('climate-claims','The global average in 2025 was 1.19 degrees Celsius above the baseline','nasa-indicator','supported','1.19 degrees Celsius above the 1951 to 1980 reference average'),
('climate-claims','The 2024 temperature anomaly was 2.0 degrees Celsius relative to the 1951 to 1980 baseline','nasa-release','not_supported',''),
('climate-claims','NASA measures temperatures with instruments carried by the Landsat 9 spacecraft','nasa-indicator','not_supported',''),
('climate-claims','NASA confirmed 2025 was the hottest year in the instrumental record','nasa-indicator','not_supported',''),
('landsat-claims','Landsat 9 was launched on September 27, 2021 from California','usgs-mission','supported','September 27, 2021'),
('landsat-claims','The two onboard sensors are the Operational Land Imager and Thermal Infrared Sensor','usgs-mission','supported','Operational Land Imager and a Thermal Infrared Sensor'),
('landsat-claims','Landsat 9 returns to the same orbital viewing cycle every sixteen days','usgs-mission','supported','repeat cycle of 16 days'),
('landsat-claims','After separation Landsat 9 reached the station in Norway after roughly eighty minutes','usgs-orbit','supported','ground station in Svalbard, Norway, approximately 80 minutes later'),
('landsat-claims','Landsat 9 and Landsat 8 provide a combined eight-day imaging repeat cycle','usgs-orbit','supported','eight-day repeat imaging cycle'),
('landsat-claims','Landsat 9 launched from Vandenberg Space Force Base in California on September 27, 2020','usgs-mission','not_supported',''),
('landsat-claims','The Landsat 9 satellite circles Earth once every 99 minutes and has a repeat cycle of 8 days','usgs-mission','not_supported',''),
('landsat-claims','Landsat 9 contacted a ground station in Iceland approximately 80 minutes after separation','usgs-orbit','not_supported',''),
]
labels={'articles':{}}
for aid,claim,target,verdict,quote in cases:
    entry=labels['articles'].setdefault(aid,{'citations':[],'repetitions':[]})
    entry['citations'].append(dict(claim=claim,target=target,label=verdict,**({'gold_quote':quote} if quote else {})))
for aid,entry in labels['articles'].items():
    lines=[f"{c['claim']} [@{c['target']}]." for c in entry['citations']]
    (corpus/f'{aid}.md').write_text(f'---\nid: {aid}\ntitle: Constructed benchmark claims\n---\n\n'+'\n\n'.join(lines)+'\n')
(root/'labels.json').write_text(json.dumps(labels,indent=2)+'\n')
(root/'sources.json').write_text(json.dumps({k:{'title':v[0],'url':v[1],'published':v[2]} for k,v in sources.items()},indent=2)+'\n')
