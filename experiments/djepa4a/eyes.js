// The map iframe reloads on each published turn. Store display preferences per tab.
const eyes = (() => {
    const episode = __EPISODE__;
    const key = 'eyes4a.' + episode;
    const panel = document.createElement('details');
    panel.id = 'eyes4a';
    panel.innerHTML = `
    <style>
    #eyes4a{position:fixed;bottom:10px;right:10px;z-index:5;background:#101c28fa;color:#e8f3ff;border:1px solid #496073;border-radius:10px;padding:10px 13px;font:12px/1.5 system-ui;max-height:calc(100vh - 90px);overflow:auto;box-shadow:0 5px 20px #0004;max-width:calc(100vw - 50px);font-variant-numeric:tabular-nums}
    #eyes4a summary{cursor:pointer;font-weight:650;letter-spacing:.3px}
    #eyes4a section{width:min(360px,calc(100vw - 56px))}
    #eyes4a.wide section{width:min(900px,calc(100vw - 56px),max(420px,calc((100vh - 395px)*1.8)))}
    #eyes4a select,#eyes4a button{box-sizing:border-box;min-width:0;background:#213444;color:white;padding:5px;border:1px solid #476171;border-radius:5px;font:inherit;cursor:pointer}
    #eyes4a .follow{width:100%;margin:8px 0 6px}
    #eyes4a .tools{display:flex;gap:7px;flex-wrap:wrap;align-items:center}
    #eyes4a .tools select{flex:auto}
    #eyes4a button{color:#8ce6f4;padding:3px 8px}
    #eyes4a input{accent-color:#7adfea;vertical-align:middle}
    #eyes4a header{display:flex;justify-content:space-between;margin:6px 0 3px;color:#b9cfdf}
    #eyes4a .pixels{display:block;width:100%;background:#08121b;cursor:crosshair;image-rendering:pixelated;outline:1px solid #354e62}
    #eyes4a .status{display:flex;align-items:center;gap:10px;margin-top:7px}
    #eyes4a .status small{color:#b1c9d9;display:block;font-size:11px}
    #eyes4a .warning{color:#ffdcaa;background:#46291c;border:1px solid #9b603a;border-radius:5px;padding:5px 8px;margin:6px 0}
    #eyes4a footer{color:#acc4d5;margin-top:7px;font-size:11px}
    #eyes4a .pixel-info{margin-top:5px;color:#d7f6ff;overflow-wrap:anywhere;min-height:36px}
    #eyeTip{position:fixed;z-index:99;pointer-events:none;white-space:pre-line;max-width:80vw;overflow-wrap:anywhere;background:#060e16f7;color:white;border:1px solid #7792a5;padding:6px 9px;border-radius:6px;font:12px/1.45 system-ui}
    .watching4a .char-marker{filter:drop-shadow(0 0 1px #ffda6d);outline:1px solid #ffda6d}
    </style>
    <summary>Spider’s eye</summary>
    <section><select class="follow" aria-label="Follow spider"></select>
    <div class="tools"><select aria-label="Retinal resolution">
        <option value="full">Full · 2°</option><option value="original">Original · 122 rays</option>
    </select><label><input type="checkbox"> Identify objects</label>
    <button type="button" aria-label="Expand retinal panel">Expand</button></div>
    <div class="readings"></div></section>`;
    const tip=document.createElement('div');
    tip.id='eyeTip';
    tip.hidden=true;
    tip.setAttribute('role','tooltip');
    document.body.append(panel,tip);
    const select=panel.querySelector('.follow'), output=panel.querySelector('.readings');
    const identify=panel.querySelector('input'), resolution=panel.querySelector('.tools select');
    const expand=panel.querySelector('button');
    resolution.value=sessionStorage.getItem('eyes.resolution')==='original'?'original':'full';
    identify.checked=sessionStorage.getItem(key+'.identify')==='yes';
    function resize(wide){
        tip.hidden=true;
        panel.classList.toggle('wide',wide);
        expand.textContent=wide?'Compact':'Expand';
        expand.setAttribute('aria-label',wide?'Compact retinal panel':'Expand retinal panel');
        sessionStorage.setItem('eyes.wide',String(wide));
    }
    resize(sessionStorage.getItem('eyes.wide')==='true');
    expand.onclick=()=>resize(!panel.classList.contains('wide'));
    resolution.onchange=()=>{
        sessionStorage.setItem('eyes.resolution',resolution.value);
        refresh();
    };
    const palette={
        shadowbeast:['Shadowbeast','#ef5656'], male:['Male spider','#58b7ff'],
        female:['Female spider','#ce8aff'], cricket:['Cricket','#64db83'],
        rat:['Rat','#ff973d'], goblin:['Goblin','#ebce43'], lizard:['Lizard','#1ac4bd'],
        terrain:['Terrain','#d3dbe2'], empty:['No hit','#0d2839'], other:['Other','#e999b3']
    };
    let turn, serial=0, current;
    const detail=document.createElement('div');
    detail.className='pixel-info';
    const hint='Hover over a pixel to inspect it';
    identify.onchange=()=>{
        sessionStorage.setItem(key+'.identify',identify.checked?'yes':'no');
        if(current) paint(current);
    };
    function draw(field,title,limit){
        const w=field.azimuth.length,h=field.elevation.length;
        const label=document.createElement('header');
        label.append(title,w+' × '+h);
        const grid=document.createElement('canvas');
        grid.className='pixels';
        grid.setAttribute('aria-label',title+' retina '+w+' by '+h);
        const size=w===90?12:36;
        grid.width=w*size;
        grid.height=h*size;
        if(title==='Rear' && w===9) grid.style.width='47.37%';
        const ctx=grid.getContext('2d');
        const gap=w===90?0:2;
        field.depth.forEach((row,y)=>row.forEach((d,x)=>{
            const light=12+81*(1-Math.sqrt(d/limit));
            const hit=current.objects[field.hits[y][x]];
            ctx.fillStyle=identify.checked?palette[hit.kind][1]:'hsl(190 58% '+light+'%)';
            ctx.fillRect(x*size,y*size,size-gap,size-gap);
            if(field.silk[y][x]){
                ctx.fillStyle='#ffd477';
                ctx.fillRect(x*size,(y+1)*size-3-gap,size-gap,3);
            }
        }));
        grid.onpointermove=grid.onpointerdown=e=>{
            const rect=grid.getBoundingClientRect();
            const x=Math.min(w-1,Math.max(0,Math.floor((e.clientX-rect.left)*w/rect.width)));
            const y=Math.min(h-1,Math.max(0,Math.floor((e.clientY-rect.top)*h/rect.height)));
            const hit=current.objects[field.hits[y][x]],d=field.depth[y][x];
            const name=hit.name+' · '+(d>=limit?'≥ ':'')+d.toFixed(2)+' ft'+(field.silk[y][x]?' · silk':'');
            const angles=field.azimuth[x]+'° clockwise · '+field.elevation[y]+'° elevation';
            detail.textContent=name+' · '+angles;
            tip.textContent=name+'\n'+angles;
            tip.hidden=false;
            tip.style.left=Math.max(4,Math.min(innerWidth-tip.offsetWidth-6,e.clientX+12))+'px';
            tip.style.top=(e.clientY>tip.offsetHeight+18?e.clientY-tip.offsetHeight-10:e.clientY+12)+'px';
        };
        grid.onpointerleave=()=>{tip.hidden=true;detail.textContent=hint;};
        output.append(label,grid);
    }
    function status(data){
        const bar=document.createElement('div');
        bar.className='status';
        const dial=document.createElement('canvas');
        dial.width=dial.height=84;
        dial.style.width=dial.style.height='42px';
        const ctx=dial.getContext('2d');
        const [forward,left,up]=data.gravity;
        const pitch=Math.asin(Math.min(1,Math.max(-1,forward)))*180/Math.PI;
        const roll=Math.atan2(-left,-up)*180/Math.PI;
        dial.title='Down as seen looking forward. The arrow shortens when gravity points ahead or behind.';
        dial.setAttribute('aria-label','Gravity direction');
        ctx.translate(42,42);
        ctx.strokeStyle='#527188';
        ctx.lineWidth=2;
        ctx.beginPath();ctx.arc(0,0,38,0,2*Math.PI);ctx.stroke();
        ctx.beginPath();ctx.moveTo(-36,0);ctx.lineTo(36,0);ctx.stroke();
        ctx.fillStyle=ctx.strokeStyle='#89eff7';
        ctx.beginPath();ctx.arc(0,0,4,0,2*Math.PI);ctx.fill();
        const len=32*Math.hypot(left,up);
        ctx.rotate(-roll*Math.PI/180);
        ctx.lineWidth=4;
        ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(0,len);ctx.stroke();
        if(len>8){
            ctx.beginPath();ctx.moveTo(-8,len-10);ctx.lineTo(0,len);ctx.lineTo(8,len-10);ctx.stroke();
        }
        const text=document.createElement('div');
        text.textContent='Turn '+turn+' · Heading '+data.heading.toFixed(1)+'° · Pitch '+pitch.toFixed(1)+'°';
        const vector=document.createElement('small');
        vector.textContent='Down (forward, left, up)  '+data.gravity.map(x=>x.toFixed(2)).join('  ·  ');
        text.append(vector);
        bar.append(dial,text);
        output.append(bar);
        if(data.occluded){
            const warning=document.createElement('div');
            warning.className='warning';
            warning.setAttribute('role','alert');
            warning.textContent='Fully occluded · All forward and rear rays read 0 ft.';
            output.append(warning);
        }
    }
    function paint(data){
        tip.hidden=true;
        output.replaceChildren();
        status(data);
        draw(data.forward,'Forward',data.limit);
        draw(data.rear,'Rear',data.limit);
        const legend=document.createElement('footer');
        if(identify.checked){
            for(const kind of new Set(Object.values(data.objects).map(o=>o.kind))){
                const [name,color]=palette[kind];
                const item=document.createElement('span');
                item.style.cssText='display:inline-block;margin-right:9px';
                const swatch=document.createElement('span');
                swatch.style.cssText='display:inline-block;width:9px;height:9px;border:1px solid #547082;background:'+color;
                item.append(swatch,' '+name);
                legend.append(item);
            }
            legend.append('Gold underline = silk');
        } else legend.textContent='Bright = near · dark = '+data.limit+' ft or farther · gold = silk';
        detail.textContent=hint;
        output.append(legend,detail);
    }
    async function refresh(){
        tip.hidden=true;
        current=null;
        const actor=select.value, ticket=++serial;
        for(const [id,{el}] of growthDots) el.classList.toggle('watching4a',id===actor && panel.open);
        output.replaceChildren();
        if(!panel.open) return;
        if(!actor){output.textContent='No living spiders';return;}
        try {
            const reply=await fetch('/retina?'+new URLSearchParams({episode,turn,actor,resolution:resolution.value}));
            if(!reply.ok) throw Error();
            const data=await reply.json();
            if(ticket!==serial) return;
            current=data;
            paint(data);
        } catch {
            if(ticket===serial) output.textContent='View unavailable for turn '+turn;
        }
    }
    function choose(){
        sessionStorage.setItem(key,select.value);
        refresh();
    }
    select.onchange=choose;
    panel.onscroll=()=>{tip.hidden=true;};
    panel.open=sessionStorage.getItem(key+'.closed')!=='yes';
    panel.ontoggle=()=>{
        sessionStorage.setItem(key+'.closed',panel.open?'no':'yes');
        if(!panel.open || !output.childElementCount) refresh();
    };
    for(const [id,{el}] of growthDots){
        el.style.cursor='pointer';
        el.addEventListener('click',()=>{
            if(!Array.from(select.options).some(o=>o.value===id)) return;
            select.value=id;
            panel.open=true;
            choose();
        });
    }
    return {show(t){
        turn=t;
        select.replaceChildren();
        for(const [id,{el}] of growthDots){
            if(el.style.display==='none'||(DEFEATED[t]||[]).includes(id)||growthHistory[id]?.death<=t) continue;
            select.add(new Option(el.dataset.name+' · '+id,id));
        }
        const preferred=sessionStorage.getItem(key);
        if(preferred) select.value=preferred;
        if(select.selectedIndex<0) select.selectedIndex=0;
        refresh();
    }};
})();
