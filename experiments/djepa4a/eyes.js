// The map iframe reloads during playback. Persist the selection within this tab.
const eyes = (() => {
    const episode = __EPISODE__;
    const key = 'eyes4a.' + episode;
    const panel = document.createElement('details');
    panel.id = 'eyes4a';
    panel.open = sessionStorage.getItem(key+'.closed') !== 'yes';
    panel.innerHTML = `
    <style>
    #eyes4a{position:fixed;bottom:12px;right:10px;z-index:5;background:#101c28f7;color:#e8f3ff;border:1px solid #496073;border-radius:10px;padding:10px 13px;font:12px/1.5 system-ui;max-height:70vh;overflow:auto;box-shadow:0 5px 20px #0004}
    #eyes4a summary{cursor:pointer;font-weight:650;letter-spacing:.3px}
    #eyes4a section{width:min(308px,75vw)}
    #eyes4a select{width:100%;margin:7px 0;background:#213444;color:white;padding:4px;border:1px solid #476171;border-radius:4px}
    #eyes4a header{display:flex;justify-content:space-between;margin:6px 0 3px;color:#a3b9c9}
    #eyes4a .pixels{display:grid;gap:2px;background:#08121b;padding:3px}
    #eyes4a .pixels i{aspect-ratio:1;border-radius:2px}
    #eyes4a i:hover{outline:1px solid white}
    #eyes4a footer{color:#acc4d5;margin-top:6px;font-size:11px}
    .watching4a .char-marker{filter:drop-shadow(0 0 1px #ffda6d);outline:1px solid #ffda6d}
    </style>
    <summary>Spider’s eye · 4A</summary>
    <section><select aria-label="Follow spider"></select><label><input type="checkbox"> Identify objects</label>
    <div class="readings"></div></section>`;
    document.body.append(panel);
    const select=panel.querySelector('select'), output=panel.querySelector('.readings');
    const identify=panel.querySelector('input');
    identify.checked=sessionStorage.getItem(key+'.identify')==='yes';
    const palette={
        shadowbeast:['Shadowbeast','#ef5656'], male:['Male spider','#58b7ff'],
        female:['Female spider','#ce8aff'], cricket:['Cricket','#64db83'],
        rat:['Rat','#ff973d'], goblin:['Goblin','#ebce43'], lizard:['Lizard','#1ac4bd'],
        terrain:['Terrain','#d3dbe2'], empty:['No hit','#0d2839'], other:['Other','#e999b3']
    };
    let turn, serial=0, current;
    const detail=document.createElement('div');
    detail.style.cssText='color:#e0edf7;overflow-wrap:anywhere';
    const hint='Hover over a pixel to inspect it';
    identify.onchange=()=>{
        sessionStorage.setItem(key+'.identify',identify.checked?'yes':'no');
        if(current) paint(current);
    };
    function draw(field, title, limit) {
        const label=document.createElement('header');
        label.append(title, field.azimuth.length+' × '+field.elevation.length);
        const grid=document.createElement('div');
        grid.className='pixels';
        grid.style.gridTemplateColumns='repeat('+field.azimuth.length+',1fr)';
        if(title==='Rear') grid.style.width='47%';
        field.depth.forEach((row,y)=>row.forEach((d,x)=>{
            const cell=document.createElement('i');
            const light=12+81*(1-Math.sqrt(d/limit));
            const hit=current.objects[field.hits[y][x]];
            cell.style.background=identify.checked?palette[hit.kind][1]:'hsl(190 58% '+light+'%)';
            const silk=field.silk[y][x];
            if(silk) cell.style.boxShadow='inset 0 -2px #ffd477';
            cell.title=hit.name+' · '+field.azimuth[x]+'° clockwise · '+field.elevation[y]+'° elevation · '+
                (d>=limit?'≥ ':'')+d.toFixed(2)+' ft'+(silk?' · silk':'');
            cell.onmouseenter=()=>{detail.textContent=hit.name+' · '+(d>=limit?'≥ ':'')+d.toFixed(2)+' ft'+(silk?' · silk':'');};
            cell.onmouseleave=()=>{detail.textContent=hint;};
            grid.append(cell);
        }));
        output.append(label,grid);
    }
    function paint(data){
        output.textContent='Turn '+turn+' · heading '+data.heading.toFixed(1)+'°';
        const vector=document.createElement('div');
        vector.title='Unit gravity vector in body coordinates';
        vector.textContent='Down (forward, left, up)  '+data.gravity.map(x=>x.toFixed(2)).join('  ·  ');
        output.append(vector);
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
        current=null;
        const actor=select.value, ticket=++serial;
        for(const [id,{el}] of growthDots) el.classList.toggle('watching4a',id===actor && panel.open);
        output.replaceChildren();
        if(!panel.open) return;
        if(!actor){output.textContent='No living spiders';return;}
        try {
            const reply=await fetch('/retina?'+new URLSearchParams({episode,turn,actor}));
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
    panel.ontoggle=()=>{
        sessionStorage.setItem(key+'.closed',panel.open?'no':'yes');
        refresh();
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
