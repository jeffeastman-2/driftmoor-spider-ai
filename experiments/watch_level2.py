"""Watch the Level-2 simulation in Driftmoor's native dungeon spectator.

Starts paused. Play/Pause/Step advance the actual simulation; the map's own
slider and Play button only replay recorded history. No model provider calls.
"""
import argparse
import asyncio
from contextlib import suppress
import json
import shutil
import hashlib
import secrets
from pathlib import Path
from aiohttp import web
from experiments.game_runtime import game_root

CONTROLS = """<span style='font-weight:normal;margin-left:1em'>
<button onclick="control('play')">Run / resume</button>
<button onclick="control('restart')">Restart with new seed</button>
<button onclick="control('pause')">Pause</button>
<button onclick="control('step')">One round</button>
<span id='simstate'>Paused · scripted baseline</span>
<label>Transcript: <select id='actorview' onchange="location.search=this.value==='all'?'?all=1':this.value==='mr'?'':'?view='+this.value">
<option value='mr'>Mr Spider</option><option value='spiders'>All spiders</option><option value='mature'>Mature spiders only</option><option value='all'>All creatures</option></select></label></span>
<script>
const viewParams=new URLSearchParams(location.search);
const actorView=viewParams.has('all')?'all':viewParams.get('view')||'mr';
window.spectatorIncludes=(cid,name='')=>{
 if(actorView==='all')return true;
 if(actorView==='mature')return cid.startsWith('freight_spider')&&!name.startsWith('Juvenile · ');
 return actorView==='spiders'?cid.startsWith('freight_spider'):cid==='freight_spider';
};
window.spectatorFocus=actorView==='all'?null:actorView==='spiders'?['freight_spider','freight_spider_female']:'freight_spider';
document.getElementById('actorview').value=actorView;
async function control(action){
 const r=await fetch('/simulation/'+action,{method:'POST'});
 const s=await r.json();document.getElementById('simstate').textContent=s.message||JSON.stringify(s);
 if(action==='restart' && r.ok)location.reload();
}
let episode=null;
async function status(){try{const r=await fetch('/simulation/status');const s=await r.json();
 if(episode!==null && episode!==s.episode){location.reload();return;}episode=s.episode;
 document.getElementById('simstate').textContent=s.message;}catch(e){document.getElementById('simstate').textContent='Disconnected';}}
setInterval(status,1000);
</script>"""


# The live map acknowledges each rendered frame. Only the currently
# displayed round can advance, even when several tabs are open.
MAP_CLOCK = """
<script>
async function followLiveRound() {
  const slider = document.getElementById('sl');
  let since = null;
  while (true) {
    await new Promise(resolve => setTimeout(resolve, 200));
    if (document.hidden || slider.value !== slider.max || window.__mapArtEditing ||
        Date.now() - (window.__mapLastInteract || 0) < 2500) {
      since = null;
      continue;
    }
    try {
      const state = await (await fetch('/simulation/status', {cache:'no-store'})).json();
      if (state.episode !== EPISODE || state.round !== ROUND) {
        location.reload();
        return;
      }
      if (!state.running) { since = null; continue; }
      since ??= performance.now();
      if (performance.now() - since < DELAY_MS) continue;
      const response = await fetch('/simulation/displayed?episode=EPISODE&round=ROUND',
                                   {method:'POST'});
      if (response.ok) { location.reload(); return; }
      since = null;
    } catch (_) { since = null; }
  }
}
window.addEventListener('load', () => requestAnimationFrame(followLiveRound));
</script>
"""


def screen_names(world):
    """Researcher-facing labels only; never supplied to creature policies."""
    special={'freight_spider':'Mr Spider' if world.spider_pair else 'Giant Spider','freight_spider_female':'Ms Spider','freight_shadowbeast':'Shadowbeast',
             'freight_master_goblin':'Freight Master'}
    return {cid:special.get(cid,world.config.characters[cid].character.name if cid in world.spiders or cid.startswith('freight_shadowbeast_') else cid.replace('_',' ').title()) for cid in world.positions}


def life_explanation(events,names):
    text=[]
    for event in events:
        actor=names.get(event.get('actor'),event.get('actor',''))
        kind=event['event']
        if kind=='nutrition_recovery':text.append(f"{actor} recovered {event['healed_hp']} HP with nutritional support.")
        elif kind=="opportunity_attack":
            target = names.get(event["mover"], event["mover"])
            outcome = "killed" if event["killed"] else event["status"]
            text.append(f"{actor} took an opportunity bite at {target} ({outcome}, {event['damage']} damage).")
        elif kind=='egg_sac_laid':text.append(f"{actor} produced an egg sac; it will hatch in two rounds.")
        elif kind=='egg_sac_hatched':text.append('An egg sac hatched into '+ ' and '.join(names.get(c,c) for c in event['children'])+'; both are hungry.')
        elif kind=="courier_arrived":text.append(f"{actor} enters from {event['origin']} bound for {event['destination']}.")
        elif kind=="courier_delivered":text.append(f"{actor} delivered the message at {event['destination']} and left.")
        elif kind=="courier_killed":text.append(f"{actor} died en route to {event['destination']}.")
        elif kind=='shadowbeast_replaced':text.append(f"{actor} appeared elsewhere after a Shadowbeast died.")
        elif kind=='starvation_damage':text.append(f"{actor} lost {event['damage_hp']} HP to starvation.")
        elif kind=='starvation_death':text.append(f"{actor} died of starvation.")
    return (' '+' '.join(text)) if text else ''


def explanation(row,names=None,tracks=None):
    """Describe recorded inputs and rules, never invent a neural chain of thought."""
    names=names or {};tracks=tracks or {}
    label=lambda token:names.get(tracks.get(token,token),token.replace('_',' ').title())
    obs=row['observation'];result=row['result'];command=row['command']
    visual={c['track'] for c in obs['contacts'] if c['modality']=='vision'}
    silk={c['track'] for c in obs['contacts'] if c['modality']=='web'}
    own=obs['self']['hp_fraction']
    births=' '.join(f"{names.get(b['actor'],b['actor'])} spawned, replacing {names.get(b['replaces'],b['replaces'])}." for b in row.get('births',[]))
    activated=' '.join(f"{names.get(a['actor'],a['actor'])} became active ({a['reason']})." for a in result.get('activations',[]))
    activated=' '.join(part for part in (activated,births) if part)
    if result.get("status") in {"entangled", "struggling", "escaped", "broke_free"}:
        who = names.get(row["actor"], row["actor"])
        return f"{who} · {result['status'].replace('_', ' ')} · moved {result['distance_ft']:.2f} ft."
    if command.get("courier"):
        return f"{names.get(row['actor'], row['actor'])} · carrying a message · moved {result['distance_ft']:.1f} ft."
    if command.get("silk_route"):
        return f"{names.get(row['actor'], row['actor'])} · moving to spin silk · {result['distance_ft']:.1f} ft."
    if command["action"] == "spin_web":
        who = names.get(row["actor"], row["actor"])
        return f"{who} · silk {command['direction']} · {result['status']} · hunger before {obs['self']['hunger']:.0%}."
    goal=row['goal']
    if row.get('controller_kind')=='pursuit':
        plan=row['plan'];target=plan.get('goal_track')
        if plan.get('selection_reason')=='learned_lifecycle_goal':
            text=f"[Learned lifecycle] {names.get(row['actor'],row['actor'])}: goal {goal}; own health {own:.0%}."
        else:
            text=(f"[Learned pursuit] {names.get(row['actor'],row['actor'])}: own health {own:.0%}; "
                  f"{len(visual)} visual and {len(silk)} silk contacts. "
                  +(f"Pursuing {label(target)} (memory age {plan['goal_age']} turns). " if target else 'No committed prey contact. ')
                  +("No pursuit task is active; rest." if plan.get('selection_reason')=='no_pursuit_goal' else "Authored motor: "+plan['selection_reason']+"." if plan.get('selection_reason')!='learned_actor' else f"Neural actor chose {command['action']} from {len(plan['candidates'])} candidates."))
        if 'hunger' in obs['self']:text+=f" Goal {goal}; hunger {obs['self']['hunger']:.0%}."
        if command['action'] in ('wrap','feed','court'):
            text+=f" {goal.title()} {label(command['target'])}: {result['status']}."
            if 'food_remaining' in result:text+=f" Food remaining {result['food_remaining']:.2f} meal units."
        if command['action']=='vibrate_web':text+=' Sends a patterned courtship vibration through the web.'
        if command.get('turn_reason')=='disperse':
            text+=' Learned dispersal chose a step away from competing siblings.'
        if goal=='defend':
            threat=plan.get('defense_track')
            text+=' Interrupted activity to fight back against '+label(threat)+'.' if threat else ' Damage interrupted the activity; attacker not identified.'
        if goal=='seek_mate':text+=' Searching for a receptive mate using local contacts.'
        if command['action']=='move':
            text+=f" Travel direction {command['heading_deg']:.1f} degrees; moved {result['distance_ft']:.1f} ft ({result['status']})."
            if 'body_heading_deg' in result:text+=f" Body heading {result['body_heading_deg']:.1f} degrees; "+(result['turn_reason'].replace('_',' ')+'.' if result.get('turn_reason') else 'facing retained.')
        elif command['action']=='attack':text+=f" Target {label(command['target'])}; engine {result['status']}; damage {result['damage']} HP."
        else:text+=f" Engine: {result['status']}."
        if result.get('target_defeated'):text+=' The target was defeated.'
        return text+(' '+activated if activated else '')
    if row.get('controller_kind')=='djepa':
        plan=row['plan']
        text=(f"[dJEPA] {names.get(row['actor'],row['actor'])}: goal {goal}; own health {own:.0%}. "
              f"Sensed {len(visual)} visual and {len(silk)} silk contacts. Chose {command['action']} "
              f"from {len(plan['candidates'])} candidates. Forecast: injury {plan['predicted_injury_hp']:.1f} HP")
        if command['action']=='attack':
            text+=f"; bite/strike permission {plan['predicted_admission']:.0%}; expected damage {plan['predicted_damage_hp']:.1f} HP. Target {label(command['target'])}; actual {result['status']}, damage {result['damage']} HP."
        elif command['action']=='move':
            text+=f". Heading {command['heading_deg']:.0f} degrees; actual movement {result['distance_ft']:.1f} ft ({result['status']})."
        else:text+=f". Engine: {result['status']}."
        if result.get('target_defeated'):text+=' The target was defeated.'
        return text+(' '+activated if activated else '')
    reason={'survive':'Health is critically low; withdraw from the nearest sensed contact.',
            'feed':'Appetite is high and a contact is available; pursue or bite.',
            'maintain_web':'No feeding contact takes priority; inspect or repair damaged local silk.',
            'rest':'No urgent sensed target or local repair; remain still.',
            'forage':'Wander, or move away from a visibly larger creature.'}[goal]
    if command.get("foraging_route"):
        reason = "Following a route between the feeding patch and home."
    text=(f"[Scripted baseline] {names.get(row['actor'],row['actor'].replace('_',' ').title())}: goal {goal}; own health {own:.0%}. "
          f"Sensed {len(visual)} visual and {len(silk)} silk contacts. {reason} "
          f"Chose {command['action']}.")
    if command['action']=='attack':
        text+=f" Target {label(command['target'])}; engine: {result['status']}; damage {result['damage']} HP."
        if result.get('target_defeated'):
            text+=' The target was defeated.'
    elif command['action']=='move':
        if goal=='feed' and obs['contacts']:
            contacts={c['track']:c for c in obs['contacts'] if c['modality']!='vision'}
            contacts.update({c['track']:c for c in obs['contacts'] if c['modality']=='vision'})
            nearest=min(contacts.values(),key=lambda c:c['range_ft'])
            text+=f" Pursuing {label(nearest['track'])}."
        text+=f" Heading {command['heading_deg']:.0f} degrees; moved {result['distance_ft']:.1f} ft ({result['status']})."
    else:
        text+=f" Engine: {result['status']}."
    return text+(' '+activated if activated else '')


class LiveRun:
    def __init__(self,output,seed=42,rounds=120,*,resume=False,model_dir=None,selection="predictive",spider_model=None,spider_facing="track",spider_local_motion=False,replenish_prey=False,feeding_cycle=False,random_prey=False,spider_pair=False,lifecycle=False):
        from spider_sim.ecology import EcologyEncounter,baseline_policies
        if model_dir and spider_model:raise ValueError('Choose species models or a single pursuit spider model')
        if feeding_cycle and not spider_model:raise ValueError("Feeding cycle requires a pursuit spider model")
        if spider_pair and not feeding_cycle:raise ValueError("Spider pair requires feeding cycle")
        if lifecycle and not spider_pair:raise ValueError("Lifecycle requires --spider-pair")
        self.lifecycle=lifecycle
        self.random_prey=random_prey;self.spider_pair=spider_pair
        self.feeding_cycle=feeding_cycle
        self.spider_local_motion=spider_local_motion
        self.replenish_prey=replenish_prey
        self.spider_facing=spider_facing
        self.spider_model=Path(spider_model).resolve() if spider_model else None
        self.selection=selection
        self.model_dir=Path(model_dir).resolve() if model_dir else None
        self.controller_signature=({'mode':'djepa','selection':selection,'weights':{species:hashlib.sha256((self.model_dir/(species+'.pt')).read_bytes()).hexdigest()
                                    for species in ('rat','spider','shadowbeast')}} if self.model_dir else {'mode':'scripted'})
        self.mode=f'dJEPA ({selection}): rats, spider and Shadowbeast' if self.model_dir else 'scripted baseline'
        if self.spider_model:
            self.controller_signature={'mode':'learned_pursuit','approach':True,'facing':spider_facing,'rest_without_goal':True,'spider_sha256':hashlib.sha256(self.spider_model.read_bytes()).hexdigest()}
            self.mode='learned pursuit spider · goal-directed facing · rest without prey · other creatures scripted' if spider_facing=='track' else 'learned pursuit spider · legacy facing · rest without prey · other creatures scripted'
        if self.spider_model and spider_local_motion:
            self.controller_signature['local_motion']='roam-and-feedback-detour-v1'
            self.mode='learned pursuit spider · local recovery and roaming · other creatures scripted'
        if replenish_prey:
            self.controller_signature['replenish_prey']=True
            self.mode+=' · rats/crickets replaced'
        if feeding_cycle:
            self.controller_signature['feeding_cycle']='hunt-wrap-feed-seek-mate-v3-damage-interrupt'
            self.mode+=' · hunt/wrap/feed/seek mate'
        if random_prey:self.controller_signature['random_prey']='valid-floor-v1';self.mode+=' · random prey spawns'
        if spider_pair:self.controller_signature['spider_pair']='fed-courtship-web-signals-v1';self.mode+=' · Mr & Ms Spider'
        if lifecycle:self.controller_signature['lifecycle']='eggs-starvation-shadowbeast-v1';self.mode+=' · eggs, births and starvation'
        from spider_sim.ecology import SHADOWBEAST_MIN_PREY_VOLUME_FT3
        self.controller_signature['scripted_shadowbeast_min_prey_volume_ft3']=SHADOWBEAST_MIN_PREY_VOLUME_FT3
        self.seed=seed;self.episode=1
        self.world=EcologyEncounter(seed,replenish_prey=self.replenish_prey,feeding_cycle=self.feeding_cycle,random_prey=self.random_prey,spider_pair=self.spider_pair,lifecycle=self.lifecycle)
        self.policies=self.make_policies(self.world)
        self.output=Path(output)
        if self.output.exists() and not resume:
            raise ValueError('Use a new output directory or --resume')
        self.output.mkdir(parents=True,exist_ok=resume)
        self.round=0;self.limit=rounds;self.running=False;self.error=None
        from spider_sim.feeding import HUNGER_PER_ROUND
        self.hunger_schedule=[{'turn':0,'rate':HUNGER_PER_ROUND}]
        from spider_sim.lifecycle import STARVATION_INTERVAL
        self.starvation_schedule=[{'turn':0,'interval':STARVATION_INTERVAL}]
        self.behavior_schedule=[{'turn':0,'modern':True}]
        self.zone_web_schedule=[{'turn':0,'enabled':True,'mate_threshold':.1}]
        records=[]
        if resume:
            # Replay with matching weights and mode; validate before touching files.
            snapshots=[json.loads(p.read_text()) for p in self.output.glob('day1_*.json')]
            if not snapshots:raise ValueError('No episode checkpoints to resume')
            saved=max(snapshots,key=lambda row:row['turn'])
            if saved.get('seed')!=seed:raise ValueError('Resume seed mismatch')
            if saved.get('controller_signature',{'mode':'scripted'})!=self.controller_signature:
                raise ValueError('Resume controller/checkpoint mismatch')
            from spider_sim.ecology import ecology_round
            # Older checkpoints used 0.1% per round. Replay their original clock,
            # then apply today's configured rate only to future rounds.
            self.hunger_schedule=saved.get('ecology_hunger_schedule',[{'turn':0,'rate':.001}])
            self.starvation_schedule=saved.get('ecology_starvation_schedule',[{'turn':0,'interval':10}])
            self.behavior_schedule=saved.get('ecology_behavior_schedule',[{'turn':0,'modern':False}])
            self.zone_web_schedule=saved.get('ecology_zone_web_schedule',[{'turn':0,'enabled':False}])
            for turn in range(saved['turn']):
                self.set_hunger_rate(turn)
                records=ecology_round(self.world,self.policies,turn)
            positions=self.visible_positions()
            hp={cid:cs.character.current_hp for cid,cs in self.world.config.characters.items()}
            webs={key:item.state for key,item in self.world.config.items.items() if 'web_bounds' in item.state}
            if (positions!=saved['current_positions'] or hp!=saved['ecology_hp'] or
                webs!=saved['ecology_web_state'] or records!=saved['ecology_decisions'] or
                (self.feeding_cycle and (self.world.incoming_damage!=saved.get('ecology_incoming_damage',{}) or self.world.food!=saved.get('ecology_food') or self.world.hunger!=saved.get('ecology_hunger') or self.world.mate_cooldown!=saved.get('ecology_mate_cooldown',{}) or self.world.mating_events!=saved.get('ecology_mating_events',[]) or self.world.web_signals!=saved.get('ecology_web_signals',{}) or {':'.join(k):v for k,v in self.world.courtship.items()}!=saved.get('ecology_courtship',{})))):
                raise ValueError('Replay differs from saved episode; resume refused without changing checkpoints')
            if self.lifecycle and self.life_state()!=saved.get('ecology_lifecycle'):
                raise ValueError('Lifecycle replay differs from saved episode')
            self.round=saved['turn'];self.episode=saved.get('episode',1)
            if self.hunger_schedule[-1]['rate']!=HUNGER_PER_ROUND:
                self.hunger_schedule.append({'turn':self.round,'rate':HUNGER_PER_ROUND})
            if self.starvation_schedule[-1]['interval']!=STARVATION_INTERVAL:
                self.starvation_schedule.append({'turn':self.round,'interval':STARVATION_INTERVAL})
        if not self.zone_web_schedule[-1]['enabled']:
            self.zone_web_schedule.append({'turn':self.round,'enabled':True,'mate_threshold':.1})
        elif self.zone_web_schedule[-1].get('mate_threshold',.2)!=.1:
            self.zone_web_schedule.append({'turn':self.round,'enabled':True,'mate_threshold':.1})
        if not self.behavior_schedule[-1]['modern']:
            self.behavior_schedule.append({'turn':self.round,'modern':True})
        self.publish(records)

    def make_policies(self,world):
        if self.spider_model:
            from spider_sim.ecology import baseline_policies,SPIDER
            from spider_sim.pursuit import load,PursuitPolicy
            model=load(self.spider_model)
            if model.value_kind!='negative_action_logit':raise ValueError('Expected the improved imitation pursuit checkpoint')
            result=baseline_policies(world,self.seed)
            result[SPIDER]=PursuitPolicy(model,approach=True,facing=self.spider_facing,rest_without_goal=True,local_motion=self.spider_local_motion,seed=self.seed)
            if self.feeding_cycle:
                from spider_sim.feeding import FeedingPolicy
                result[SPIDER]=FeedingPolicy(result[SPIDER])
                if self.spider_pair:
                    from spider_sim.ecology import FEMALE_SPIDER
                    result[FEMALE_SPIDER]=FeedingPolicy(PursuitPolicy(model,approach=True,facing=self.spider_facing,rest_without_goal=True,local_motion=True,seed=self.seed+1))
            return result
        if self.model_dir:
            from spider_sim.djepa_ecology import policies
            return policies(world,self.model_dir,self.seed,self.selection)
        from spider_sim.ecology import baseline_policies
        return baseline_policies(world,self.seed)

    def status(self):
        mode='Failed' if self.error else 'Complete' if self.round>=self.limit else 'Running' if self.running else 'Paused'
        return {'episode':self.episode,'seed':self.seed,'round':self.round,'limit':self.limit,'running':self.running,'error':self.error,
                'message':f'{mode} · episode {self.episode} · seed {self.seed} · round {self.round}/{self.limit} · {self.mode}'+(f' · {self.error}' if self.error else '')}

    def restart(self,seed=None):
        """Reset world, RNG and policy memory, preserving the previous episode."""
        from spider_sim.ecology import EcologyEncounter,baseline_policies
        next_seed=self.seed if seed is None else seed
        world=EcologyEncounter(next_seed,replenish_prey=self.replenish_prey,feeding_cycle=self.feeding_cycle,random_prey=self.random_prey,spider_pair=self.spider_pair,lifecycle=self.lifecycle)
        previous_seed=self.seed
        self.seed=next_seed
        try:policies=self.make_policies(world)
        except Exception:
            self.seed=previous_seed
            raise
        archive=self.output/'previous_episodes'/f'episode-{self.episode:04d}'
        archive.mkdir(parents=True,exist_ok=False)
        self.running=False
        for path in list(self.output.glob('day1_*.json'))+[self.output/'echoing_caverns_level2_map.html']:
            if path.exists():shutil.move(str(path),archive/path.name)
        self.world=world;self.policies=policies
        from spider_sim.feeding import HUNGER_PER_ROUND
        self.hunger_schedule=[{'turn':0,'rate':HUNGER_PER_ROUND}]
        from spider_sim.lifecycle import STARVATION_INTERVAL
        self.starvation_schedule=[{'turn':0,'interval':STARVATION_INTERVAL}]
        self.behavior_schedule=[{'turn':0,'modern':True}]
        self.zone_web_schedule=[{'turn':0,'enabled':True,'mate_threshold':.1}]
        self.round=0;self.episode+=1;self.error=None
        self.publish([])

    def visible_positions(self):
        hidden=getattr(self.world,'retired_carcasses',set())
        if getattr(self.world, 'messengers', None):
            hidden = hidden | self.world.messengers.departed
        return {cid:{'x':p[0],'y':p[1],'zone':p[2]} for cid,p in self.world.positions.items() if cid not in hidden}

    def set_hunger_rate(self,turn):
        modern=next(change['modern'] for change in reversed(self.behavior_schedule) if change['turn']<=turn)
        if modern and not getattr(self.world,'modern_pacing',True):
            for cid,until in self.world.mate_cooldown.items():
                self.world.mate_cooldown[cid]=min(until,self.world.elapsed_seconds+120)
        self.world.modern_pacing=modern
        self.world.mate_cooldown_seconds=120 if modern else 3600
        zone_config=next(change for change in reversed(self.zone_web_schedule) if change['turn']<=turn)
        zone_webs=zone_config['enabled']
        self.world.zone_webs=zone_webs
        self.world.carcass_decay_rounds=0 if zone_webs else 5 if modern else None
        for cid,policy in self.policies.items():
            policy.mate_hunger_threshold=zone_config.get('mate_threshold',.2) if zone_webs else .1 if modern else .001
            policy.resume_hunting=.2 if zone_webs else .6
            policy.courtship_ready=(not zone_webs or (self.world.elapsed_seconds>=self.world.mate_cooldown.get(cid,0) and self.world.config.characters[cid].character.current_hp/self.world.max_hp[cid]>=.35))
        self.world.starvation_interval=next(change['interval'] for change in reversed(self.starvation_schedule) if change['turn']<=turn)
        self.world.hunger_per_round=next(change['rate'] for change in reversed(self.hunger_schedule) if change['turn']<=turn)

    def step(self):
        from spider_sim.ecology import ecology_round
        if self.round>=self.limit or self.error:
            return
        self.set_hunger_rate(self.round)
        records=ecology_round(self.world,self.policies,self.round)
        self.round+=1
        self.publish(records)
        if self.round>=self.limit:
            self.running=False

    def life_state(self):
        if not self.lifecycle:return None
        w=self.world
        return {'egg_sacs':w.egg_sacs,'spiders':w.spiders,'starvation_ticks':w.starvation_ticks,
                'replaced_beasts':sorted(w.replaced_beasts),'events':w.lifecycle_events}

    def publish(self,records):
        from engine.map_renderer import render_turn_slider_html
        world=self.world
        names=screen_names(world)
        # Freeze life stage in each turn's transcript, including juvenile deaths.
        young = set(world.juveniles or {}) | {e['actor'] for e in getattr(world,'lifecycle_events',[]) if e['event']=='juvenile_death'}
        for cid in young:
            names[cid] = 'Juvenile · ' + names[cid]
        snapshot={'ecology_zone_web_schedule':self.zone_web_schedule,'ecology_behavior_schedule':self.behavior_schedule,'ecology_starvation_schedule':self.starvation_schedule,'ecology_hunger_schedule':self.hunger_schedule,'ecology_lifecycle':self.life_state(),'ecology_incoming_damage':world.incoming_damage,'ecology_web_signals':world.web_signals,'ecology_courtship':{':'.join(k):v for k,v in world.courtship.items()},'ecology_mate_cooldown':world.mate_cooldown,'ecology_mating_events':world.mating_events,'ecology_food':world.food,'ecology_hunger':world.hunger,'ecology_births':world.last_births,'controller_signature':self.controller_signature,'episode':self.episode,'seed':self.seed,'turn':self.round,'scene_place_path':world.geometry.place_path,
            'active_characters':sorted(world.active),
            'current_positions':self.visible_positions(),
            'character_results':[{'character_id':r['actor'],'character_name':names[r['actor']],
                'narration':{'prose':explanation(r,names,{token:cid for cid,token in world.tokens[r['actor']].items()})+life_explanation(r.get('lifecycle_events',[]),names)}} for r in records],
            'ecology_decisions':records,
            'ecology_hp':{cid:cs.character.current_hp for cid,cs in world.config.characters.items()},
            'ecology_web_state':{key:item.state for key,item in world.config.items.items() if 'web_bounds' in item.state}}
        path=self.output/f'day1_{self.round:05d}.json'
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(snapshot,indent=2)+'\n');temp.replace(path)
        path=self.output/'echoing_caverns_level2_map.html';temp=path.with_suffix('.tmp')
        # Observer map: all placed residents are visible to the researcher, not to policies.
        render_turn_slider_html(world.config.geometry_path,temp,snapshot_dir=self.output,
            title='Level-2 ecology · observer map · '+self.mode,live_refresh_secs=None if getattr(self, "display_interval", None) else 2,
            show_web_overlays=world.physical_silk or not (self.spider_pair and self.zone_web_schedule[-1]['enabled']),
            show_item_labels=not (self.spider_pair and self.zone_web_schedule[-1]['enabled']),
            start_characters=set(self.visible_positions()),item_details=world.config.items,
            start_positions={cid:p[:2] for cid,p in world.positions.items() if cid in self.visible_positions()},scene_geometry=world.geometry,
            visited_places={world.geometry.place_path},
            char_colors={**{cid:('#58b7ff' if sex=='male' else '#ff69d4') for cid,sex in world.spiders.items()},
                         **{cid:'#e64b28' for cid in world.positions if cid.startswith('freight_shadowbeast')}},
            character_symbols={cid:('🕷' if cid in world.spiders else '🐀' if 'rat_' in cid else '🦗' if 'cricket_' in cid
                                    else '🦎' if 'lizard_' in cid else '◆') for cid in world.positions})
        if getattr(self, "display_interval", None):
            clock = (MAP_CLOCK.replace("EPISODE", str(self.episode))
                     .replace("ROUND", str(self.round))
                     .replace("DELAY_MS", str(int(self.display_interval*1000))))
            with temp.open("a") as stream:
                stream.write(clock)
        if getattr(self, "decorate_map", None):
            temp.write_text(self.decorate_map(temp.read_text()))
        temp.replace(path)


def create_app(run,interval=2.):
    from web_spectator import create_app as spectator_app
    controls = CONTROLS.replace("Paused · scripted baseline", "Paused · " + run.mode) if getattr(run, "decorate_map", None) else CONTROLS
    app=spectator_app(run.output,controls_html=controls)
    @web.middleware
    async def transcript_filter(request, handler):
        response = await handler(request)
        if request.path == "/" and request.query.get("view") == "mature":
            # The shared Driftmoor page normally passes only the identifier.
            response.text = response.text.replace("window.spectatorIncludes(l.cid)", "window.spectatorIncludes(l.cid,l.name)")
        return response
    app.middlewares.append(transcript_filter)
    async def status(request):
        return web.json_response(run.status())
    async def control(request):
        action=request.match_info['action']
        if action=='play':
            run.running=run.round<run.limit and not run.error
        elif action=='pause':run.running=False
        elif action=='restart':
            seed=(run.seed+1+secrets.randbelow(2**31-1)) % 2**31
            run.restart(seed=seed)
        elif action=='displayed' and getattr(run, 'display_interval', None):
            if (run.running and request.query.get('episode') == str(run.episode)
                    and request.query.get('round') == str(run.round)):
                try:run.step()
                except Exception as exc:
                    run.error=str(exc)
                    run.running=False
        elif action=='step':
            run.running=False
            try:run.step()
            except Exception as exc:
                run.error=str(exc);raise
        else:raise web.HTTPNotFound()
        return web.json_response(run.status())
    async def refresh(request):
        from models.geometry_loader import load_geometry
        from models.space_time import Position
        geometry=load_geometry(run.world.config.geometry_path)
        if any(not geometry.zone_at(Position(*p[:2])) for p in run.world.positions.values()):
            raise web.HTTPBadRequest(text="Edited geometry excludes an existing resident")
        geometry.starting_positions=run.world.geometry.starting_positions
        run.world.geometry=geometry
        run.world.config.scene_geometry=geometry
        current=run.output/f'day1_{run.round:05d}.json'
        records=json.loads(current.read_text()).get('ecology_decisions',[])
        run.publish(records)
        return web.json_response({'refreshed':True})
    async def loop():
        while True:
            await asyncio.sleep(interval)
            if run.running:
                try:run.step()
                except Exception as exc:
                    run.error=str(exc);run.running=False
    async def lifecycle(app):
        task=asyncio.create_task(loop())
        yield
        task.cancel()
        with suppress(asyncio.CancelledError):await task
    app.add_routes([web.get('/simulation/status',status),web.post('/simulation/{action}',control),
                    web.post('/refresh-geometry',refresh)])
    if not getattr(run, "display_interval", None):
        app.cleanup_ctx.append(lifecycle)
    if hasattr(run, "retina_response"):
        async def retina(request):
            return run.retina_response(request)
        app.router.add_get("/retina", retina)
    return app


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--driftmoor-root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--rounds',type=int,default=120)
    parser.add_argument('--interval',type=float,default=2.)
    parser.add_argument('--port',type=int,default=8081)
    parser.add_argument('--selection',choices=['predictive','proposal'],default='predictive',help='Neural forecast scoring or proposal-only diagnostic')
    parser.add_argument('--lifecycle',action='store_true',help='Egg sacs, two-turn male/female hatching, Shadowbeast replacement, and starvation')
    parser.add_argument('--random-prey',action='store_true',help='Spawn replacement prey in random valid zones and floor positions')
    parser.add_argument('--spider-pair',action='store_true',help='Add Ms Spider with independent hunger and fed-only courtship')
    parser.add_argument('--feeding-cycle',action='store_true',help='Authored hunt/wrap/feed/seek mate spider goals')
    parser.add_argument('--spider-local-motion',action='store_true',help='Authored gentle roaming and local blocked-movement recovery')
    parser.add_argument('--replenish-prey',action='store_true',help='Replace each dead rat/cricket with one newborn at its authored home')
    parser.add_argument('--spider-facing',choices=['track','legacy'],default='track',help='Separate pursuit travel direction and body heading, or reproduce legacy coupling')
    parser.add_argument('--spider-model',type=Path,help='Improved learned pursuit checkpoint for spider only; other residents scripted')
    parser.add_argument('--models',type=Path,help='Directory containing rat.pt, spider.pt and shadowbeast.pt; default remains scripted')
    parser.add_argument('--resume',action='store_true',help='Validate deterministic replay of the existing episode, then pause at its last round')
    args=parser.parse_args()
    if not 1<=args.rounds<=5000 or not .1<=args.interval<=60:
        parser.error('Use 1..5000 rounds and a finite interval from .1 to 60 seconds')
    if args.models and args.spider_model:parser.error('Choose --models or --spider-model, not both')
    game_root(args.driftmoor_root)
    run=LiveRun(args.output,args.seed,args.rounds,resume=args.resume,model_dir=args.models,selection=args.selection,spider_model=args.spider_model,spider_facing=args.spider_facing,spider_local_motion=args.spider_local_motion,replenish_prey=args.replenish_prey,feeding_cycle=args.feeding_cycle,random_prey=args.random_prey,spider_pair=args.spider_pair,lifecycle=args.lifecycle)
    print(f'Open http://localhost:{args.port}/ — starts paused; {run.mode}')
    web.run_app(create_app(run,args.interval),host='127.0.0.1',port=args.port)

if __name__=='__main__':main()
