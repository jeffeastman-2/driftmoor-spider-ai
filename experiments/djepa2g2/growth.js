// Runs inside the spectator iframe at each historical or live turn.
const growthHistory = __HISTORY__;
const sacTimes = __SAC_TIMES__;
const sacMarkers = document.querySelectorAll('[data-item^="spider_egg_sac_"]');
const growthBox = document.createElement('div');
growthBox.style.cssText = 'position:absolute;top:48px;right:9px;z-index:2;background:#111a21ed;color:#e5edf3;border:1px solid #586572;border-radius:7px;padding:7px 10px;font:12px/1.5 system-ui;pointer-events:none';
document.body.append(growthBox);
const growthDots = new Map();
const growthTrails = new Map();
document.querySelectorAll('[data-trail]').forEach(el=>growthTrails.set(el.dataset.trail,el));
let growthHover = '';
let growthSummary = '';
const growthDetails = new Map();
function showGrowthDetail(){
    growthBox.textContent=growthSummary;
    const detail=growthDetails.get(growthHover);
    if (!detail) return;
    const block=document.createElement('div');
    block.style.cssText='margin-top:5px;border-top:1px solid #52606a;padding-top:5px;white-space:pre-line';
    block.textContent=detail;
    growthBox.append(block);
}
document.querySelectorAll('[data-char]').forEach(el=>{
    const id=el.dataset.char;
    if (!id.startsWith('freight_spider')) return;
    const dot=el.querySelector('.char-marker > circle:last-of-type');
    growthDots.set(id,{el,dot,adult:dot.getAttribute('stroke'),fill:dot.getAttribute('fill')});
    el.addEventListener('mouseenter',()=>{growthHover=id;showGrowthDetail();});
    el.addEventListener('mouseleave',()=>{growthHover='';showGrowthDetail();});
});
function updateGrowth(turn){
    // The engine retains hatch records. Draw sacs only during incubation.
    for (const el of sacMarkers) {
        const span=sacTimes[el.dataset.item];
        if (!span) continue;
        const [laid, hatched]=span;
        el.style.display=turn>=laid && (hatched===null || turn<hatched)?'':'none';
        el.querySelector('title').textContent='Incubating egg sac · laid on turn '+laid;
    }
    let juvenile=0,adult=0;
    growthDetails.clear();
    for (const [id,{el,dot,adult:color,fill}] of growthDots){
        const r=growthHistory[id];
        if (el.style.display==='none' || (r && r.born>turn)) continue;
        const young=r && (r.mature===undefined || turn<r.mature);
        const dead=(DEFEATED[turn]||[]).includes(id) || (r && r.death<=turn);
        if (!dead) { if (young) juvenile++; else adult++; }
        const stroke=young?'#cfdae2':color;
        dot.setAttribute('fill',young?'#aabac6':fill);
        dot.setAttribute('stroke',stroke);
        dot.setAttribute('stroke-width',young?'.24':'.4');
        dot.setAttribute('r',young?'1.85':'2.3');
        el.querySelector('.char-marker text').setAttribute('font-size',young?'3.1':'4');
        growthTrails.get(id)?.setAttribute('stroke',stroke);
        const age=r?Math.min(turn,r.death??turn)-r.born:null;
        let detail=el.dataset.name+' · '+(young?'Juvenile':'Adult')+(dead?' · dead':'');
        if(young){
            const food=r.food.filter(pair=>pair[0]<=turn).at(-1)?.[1]??0;
            detail+='\nAge  '+age+' / 200 turns  ·  '+Math.min(100,Math.floor(age/2))+'%';
            detail+='\nFood  '+food.toFixed(3)+' / 0.500  ·  '+Math.min(100,Math.floor(food*200))+'%';
        }else detail+=r?'\nAge  '+age+' turns · Matured at '+(r.mature-r.born):'\nFounder · starting age unknown';
        const rate=young && r.speed ? r.speed.filter(pair=>pair[0]<=turn).at(-1)?.[1] : 30;
        detail+='\nMovement allowance  '+rate+' ft / turn';
        growthDetails.set(id,detail);
        el.querySelector('title').textContent=detail;
    }
    growthSummary='Silver juveniles '+juvenile+'   ·   Adults '+adult+'   ·   Hover for age';
    showGrowthDetail();
}
