'use strict';
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (v, digits=1) => Number.isFinite(v) ? v.toLocaleString(undefined,{maximumFractionDigits:digits}) : '—';
const labels = {unreviewed:'Not reviewed',reviewed:'Reviewed',flagged:'Flagged',excluded:'Exclusion proposed'};
const fields = ['calories_kcal','protein_g','carbs_g','fat_g'];
const state = {library:[],key:null,data:null,items:[],selected:null,page:0,group:null,loadToken:0,saving:false};
const PAGE = 24;
let toastTimer;
function toast(text){$('save-status').textContent=text;$('save-status').classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('save-status').classList.remove('show'),6000);}
function imageURL(item){return '/image/'+encodeURIComponent(state.key)+'/'+encodeURIComponent(item.id);}
function status(item){return item ? state.data.reviews[item.id]?.status || 'unreviewed' : 'unreviewed';}
function draftKey(item){return 'macs-review:'+state.key+':'+state.data.summary.manifest_sha256+':'+item.id;}
function draft(item){try{return sessionStorage.getItem(draftKey(item));}catch{return null;}}
function rememberDraft(item,value){try{sessionStorage.setItem(draftKey(item),value);}catch{/* Server save still works if browser storage is unavailable. */}}
function forgetDraft(item){try{sessionStorage.removeItem(draftKey(item));}catch{/* Optional draft cache. */}}
function attention(item){return item.flags.some(f=>f.severity!=='info');}
function chip(text,cls=''){return '<span class="chip '+cls+'">'+esc(text)+'</span>';}
function membership(item){return item.membership==='included'?'In evaluation':'Excluded / alternate';}
function renderLibrary(){
 $('library').innerHTML=state.library.map(d=>'<button class="dataset '+(!d.available?'unavailable':d.included_issues?'has-issues':'')+'" data-dataset="'+esc(d.id)+'" aria-current="'+(d.id===state.key)+'"><span class="dot"></span><strong>'+esc(d.name)+'</strong><small>'+(d.available?fmt(d.included,0)+' in eval · '+fmt(d.excluded,0)+' excluded / alternate':'Not available locally')+'</small></button>').join('');
}
function renderStats(){
 const d=state.data.summary,reviewed=state.data.items.filter(i=>i.membership==='included'&&status(i)==='reviewed').length;
 $('stats').innerHTML=[
  [fmt(d.included,0),'In current evaluation'],[fmt(d.excluded,0),'Excluded / alternate source views'],
  [fmt(d.attention,0),'Samples with automatic inspection flags'],[fmt(reviewed,0)+' <small>/ '+fmt(d.included,0)+'</small>','Human-reviewed in current evaluation']
 ].map(([n,t])=>'<div class="stat"><strong>'+n+'</strong><span>'+t+'</span></div>').join('');
}
function resetControls(){for(const id of ['search','cal-min','cal-max'])$(id).value='';$('membership').value='included';$('review-state').value='all';$('flag-filter').value='all';$('sort').value='manifest';state.group=null;}
function applyFilters(resetPage=true){
 if(!state.data)return;
 const query=$('search').value.trim().toLowerCase(),scope=$('membership').value,review=$('review-state').value,flags=$('flag-filter').value;
 const lo=$('cal-min').value===''?null:Number($('cal-min').value),hi=$('cal-max').value===''?null:Number($('cal-max').value);
 state.items=state.data.items.filter(item=>{
  const kcal=item.target.calories_kcal;
  return (scope==='all'||item.membership===scope)&&(review==='all'||status(item)===review)
   &&(flags==='all'||flags==='attention'&&attention(item)||flags==='issues'&&item.flags.some(f=>f.severity==='issue')||item.flags.some(f=>f.code===flags))
   &&(!state.group||item.group_id===state.group)
   &&(!query||(item.id+' '+(item.group_id||'')+' '+item.ingredients.map(i=>i.name).join(' ')).toLowerCase().includes(query))
   &&(lo===null||Number.isFinite(kcal)&&kcal>=lo)&&(hi===null||Number.isFinite(kcal)&&kcal<=hi);
 });
 const mode=$('sort').value;
 if(mode==='cal-desc')state.items.sort((a,b)=>(b.target.calories_kcal??-Infinity)-(a.target.calories_kcal??-Infinity));
 if(mode==='cal-asc')state.items.sort((a,b)=>(a.target.calories_kcal??Infinity)-(b.target.calories_kcal??Infinity));
 if(mode==='mass-desc')state.items.sort((a,b)=>(b.mass_g??-Infinity)-(a.mass_g??-Infinity));
 if(mode==='flags')state.items.sort((a,b)=>b.flags.filter(f=>f.severity!=='info').length-a.flags.filter(f=>f.severity!=='info').length);
 if(resetPage)state.page=0;
 if(!state.items.some(i=>i.id===state.selected))state.selected=state.items[0]?.id||null;
 $('group-filter').hidden=!state.group;$('group-filter').textContent='Group: '+state.group+' ×';
 $('results').textContent=fmt(state.items.length,0)+' of '+fmt(state.data.items.length,0)+' source samples / views';
 renderStats();renderGrid();renderDetail();
}
function renderGrid(){
 const pages=Math.max(1,Math.ceil(state.items.length/PAGE));state.page=Math.max(0,Math.min(state.page,pages-1));
 $('grid').innerHTML=state.items.slice(state.page*PAGE,(state.page+1)*PAGE).map(item=>{
  const review=status(item),n=item.flags.filter(f=>f.severity!=='info').length;
  return '<button class="card" data-sample="'+esc(item.id)+'" aria-pressed="'+(state.selected===item.id)+'">'+(item.has_image?'<img loading="lazy" decoding="async" src="'+imageURL(item)+'" alt="'+esc(item.id)+'">':'<div class="missing">Image unavailable</div>')+'<div class="cardbody"><div class="cardid">'+esc(item.id)+'</div><div class="cardfacts"><strong>'+fmt(item.target.calories_kcal)+' kcal</strong> · '+fmt(item.mass_g)+' g</div><div class="cardfoods">'+esc(item.ingredients.map(i=>i.name).join(', ')||'No ingredient annotation')+'</div><div class="chips">'+chip(item.membership==='included'?'In eval':'Excluded / alternate',item.membership)+chip(labels[review],review==='excluded'?'proposed':review)+(n?chip(n+' inspection '+(n===1?'flag':'flags'),'attention'):'')+'</div></div></button>';
 }).join('')||'<div class="empty">No samples match these filters. Reset filters to see the evaluation population.</div>';
 $('page-label').textContent='Page '+(state.page+1)+' of '+pages;$('previous').disabled=state.page===0;$('next').disabled=state.page>=pages-1;
}
function selectItem(id){state.selected=id;const idx=state.items.findIndex(i=>i.id===id);if(idx>=0)state.page=Math.floor(idx/PAGE);renderGrid();renderDetail();}
function renderDetail(){
 const item=state.data.items.find(i=>i.id===state.selected),el=$('detail');
 if(!item){el.innerHTML='<div class="empty">Select a sample to inspect its labels.</div>';return;}
 const r=state.data.reviews[item.id],review=status(item),savedNote=r?.note||'',localDraft=draft(item),note=localDraft??savedNote;
 const ingredients=item.ingredients.map(i=>'<tr><td>'+esc(i.name)+(i.used_in_target===false?'<br><span class="chip attention">Record omitted from eval target</span>':'')+'</td><td>'+fmt(i.grams,2)+'</td><td>'+fmt(i.calories_kcal,2)+'</td><td>'+fmt(i.protein_g,2)+'</td><td>'+fmt(i.carbs_g,2)+'</td><td>'+fmt(i.fat_g,2)+'</td></tr>').join('');
 const index=state.items.findIndex(i=>i.id===item.id);
 const source=state.data.summary.source,sourceURL=/^https?:\/\//.test(source)?'<a href="'+esc(source)+'" target="_blank" rel="noopener">Dataset source ↗</a>':esc(source);
 const overlap=state.key==='nutrition5k'?'<p><a href="/overlap?test='+encodeURIComponent(item.id)+'&photos=all" target="_blank" rel="noopener">Inspect training ingredient matches ↗</a></p>':'';
 el.innerHTML='<div class="detailhead"><p class="eyebrow">Sample '+(index>=0?fmt(index+1,0)+' / '+fmt(state.items.length,0):'inspection')+'</p><h2>'+esc(item.id)+'</h2><div class="chips">'+chip(membership(item),item.membership)+chip(labels[review],review==='excluded'?'proposed':review)+'</div></div>'
  +'<div class="photo">'+(item.has_image?'<img src="'+imageURL(item)+'" alt="Full uncropped source photo '+esc(item.id)+'"><a class="original" href="'+imageURL(item)+'" target="_blank" rel="noopener">Open original ↗</a>':'<div class="empty">Source image is not available locally.</div>')+'</div>'
  +'<section class="detailsection"><h3>Evaluation targets & source amounts</h3><div class="facts">'+[[item.target.calories_kcal,'kcal'],[item.mass_g,'g food amount'],[item.target.protein_g,'g protein'],[item.target.carbs_g,'g carbohydrate'],[item.target.fat_g,'g fat'],[item.mass_g>0&&Number.isFinite(item.target.calories_kcal)?item.target.calories_kcal/item.mass_g*100:null,'kcal / 100 g · derived']].map(([v,label])=>'<div class="fact"><strong>'+fmt(v,1)+'</strong><span>'+label+'</span></div>').join('')+'</div>'+(fields.some(f=>Number.isFinite(item.target[f])&&Number.isFinite(item.source_target[f])&&Math.abs(item.target[f]-item.source_target[f])>1e-6)?'<div class="warning"><strong>Native totals differ from the evaluation targets.</strong><br>'+fields.filter(f=>Number.isFinite(item.source_target[f])).map(f=>esc(f)+': eval '+fmt(item.target[f],2)+' / source '+fmt(item.source_target[f],2)).join('<br>')+'</div>':'')+'<p class="detailnote">'+esc(item.source_note||state.data.summary.label_scope)+'</p>'+(item.exclusion_reason?'<div class="warning info"><strong>Source exclusion:</strong> '+esc(item.exclusion_reason)+'</div>':'')+item.flags.map(f=>'<div class="warning '+esc(f.severity)+'">'+esc(f.message)+'</div>').join('')+'</section>'
  +'<section class="detailsection"><h3>Ingredients / linked food records</h3>'+(ingredients?'<div class="tablewrap"><table><thead><tr><th>Source food</th><th>g</th><th>kcal</th><th>P (g)</th><th>C (g)</th><th>F (g)</th></tr></thead><tbody>'+ingredients+'</tbody></table></div>':'<p class="detailnote">No ingredient annotation is supplied. Missing labels are displayed as —.</p>')
  +(item.group_id?'<p class="detailnote">Group: <strong>'+esc(item.group_id)+'</strong> · '+fmt(item.group_size,0)+' source samples</p><button class="textbutton" id="related">Show this group / participant →</button>':'')+overlap+'</section>'
  +'<section class="detailsection review"><div class="review-title"><h3>Human review</h3><span id="draft-status">'+(note!==savedNote?'Unsaved note':r?'Saved '+new Date(r.updated_at).toLocaleString():'Not yet reviewed')+'</span></div><label for="review-note" class="sr">Review note or proposed exclusion reason</label><textarea id="review-note" maxlength="4000" placeholder="Does the photo match the food, portion amount and labels? Record concerns or an exclusion reason.">'+esc(note)+'</textarea><div class="reviewbuttons"><button class="button primary" data-review="reviewed">Reviewed · R</button><button class="button warn" data-review="flagged">Flag · F</button><button class="button danger" data-review="excluded">Propose exclusion</button><button class="button" data-review="'+review+'">Save note</button><button class="textbutton" data-review="unreviewed">Reset status</button></div><p class="detailnote">Saved notes do not change source labels or the evaluation manifest. Exclusion proposals need a reason and remain proposals.</p></section>'
  +'<details class="detailsection evidence"><summary>Source identity & integrity</summary><dl><dt>Dataset</dt><dd>'+sourceURL+'</dd><dt>Manifest SHA-256</dt><dd>'+esc(state.data.summary.manifest_sha256)+'</dd><dt>Image checksum</dt><dd>'+esc(item.checksum||'unavailable')+'</dd><dt>Expected image SHA-256</dt><dd>'+esc(item.image_sha256||'Not recorded for this excluded source image')+'</dd><dt>Actual image SHA-256</dt><dd>'+esc(item.actual_sha256||'unavailable')+'</dd><dt>Image file</dt><dd>'+esc(item.image_path)+'</dd><dt>Format</dt><dd>'+esc(item.media_type||'unrecognized')+'</dd>'+(item.path_resolution?'<dt>Path resolution</dt><dd>'+esc(item.path_resolution)+'</dd>':'')+(item.conversion?'<dt>Source format conversion</dt><dd>'+esc(JSON.stringify(item.conversion))+'</dd>':'')+(item.matching_train_ids?.length?'<dt>Exact training recipe matches</dt><dd>'+esc(item.matching_train_ids.join(', '))+'</dd>':'')+'</dl></details>';
 $('review-note').addEventListener('input',()=>{rememberDraft(item,$('review-note').value);$('draft-status').textContent='Unsaved note';});
 if($('related'))$('related').onclick=()=>{state.group=item.group_id;$('membership').value='all';applyFilters();};
 for(const b of el.querySelectorAll('[data-review]')){b.disabled=state.saving;b.onclick=()=>saveReview(b.dataset.review);}
 const params=new URLSearchParams({dataset:state.key,sample:item.id,membership:$('membership').value});history.replaceState(null,'','?'+params.toString());
}
async function saveReview(nextStatus){
 if(state.saving||!state.data||!state.selected)return;
 const item=state.data.items.find(i=>i.id===state.selected),data=state.data,key=state.key,note=$('review-note').value;
 if(nextStatus==='excluded'&&!note.trim()){toast('Add a reason before proposing an exclusion.');$('review-note').focus();return;}
 state.saving=true;for(const b of $('detail').querySelectorAll('[data-review]'))b.disabled=true;
 try{
  const response=await fetch('/api/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset_id:key,id:item.id,manifest_sha256:data.summary.manifest_sha256,status:nextStatus,note})});
  const saved=await response.json();if(!response.ok)throw Error(saved.error||'Could not save review');
  data.reviews[item.id]=saved;
  try{sessionStorage.removeItem('macs-review:'+key+':'+data.summary.manifest_sha256+':'+item.id);}catch{/* Optional draft cache. */}
  toast('Saved: '+labels[nextStatus]+'. Source data unchanged.');
 }catch(error){toast('Review not saved: '+error.message);}
 finally{state.saving=false;if(state.data===data)applyFilters(false);else if(state.data)renderDetail();}
}
async function loadDataset(key,initialSample=null,initialMembership=null){
 const token=++state.loadToken;state.key=key;state.data=null;state.items=[];state.selected=null;state.page=0;resetControls();renderLibrary();$('grid').innerHTML='<div class="empty">Loading images, labels and saved reviews…</div>';$('detail').innerHTML='<div class="empty">Loading dataset…</div>';$('export').disabled=true;
 const summary=state.library.find(d=>d.id===key);$('title').textContent=summary.name;$('scope').textContent=summary.label_scope||summary.error||'';
 if(!summary.available){$('stats').innerHTML='';$('notices').innerHTML='<div class="notice">'+esc(summary.error)+'</div>';$('grid').innerHTML='<div class="empty">This dataset is not available locally. See configs/image-browser.toml for its declared source files.</div>';$('detail').innerHTML='';return;}
 try{
  const response=await fetch('/api/datasets/'+encodeURIComponent(key));if(!response.ok)throw Error('Could not load dataset');const data=await response.json();if(token!==state.loadToken)return;
  state.data=data;const d=data.summary;$('split').textContent=d.dataset+' / '+d.split;$('scope').textContent=d.label_scope;
  $('integrity').classList.toggle('warn',d.included_issues>0);$('integrity').textContent=d.included_issues?fmt(d.included_issues,0)+' included samples with integrity / label issues':'Included image checksums verified';
  $('notices').innerHTML=d.notices.map(x=>'<div class="notice">'+esc(x)+'</div>').join('');
  const flagNames=new Map();for(const item of data.items)for(const f of item.flags)flagNames.set(f.code,f.code.replaceAll('-',' '));
  $('flag-filter').innerHTML='<option value="all">All samples</option><option value="attention">Needs inspection</option><option value="issues">Integrity / label issues</option>'+[...flagNames].sort().map(([k,v])=>'<option value="'+esc(k)+'">'+esc(v)+' ('+fmt(d.flag_counts[k],0)+')</option>').join('');
  if(initialSample){const item=data.items.find(i=>i.id===initialSample);if(item){state.selected=item.id;$('membership').value=['included','excluded','all'].includes(initialMembership)?initialMembership:item.membership;}}
  applyFilters();if(initialSample&&state.items.some(i=>i.id===initialSample))selectItem(initialSample);$('export').disabled=false;
 }catch(error){if(token!==state.loadToken)return;$('grid').innerHTML='<div class="empty">'+esc(error.message)+'</div>';toast(error.message);}
}
function exportReview(){
 if(!state.data)return;
 const data=state.data;
 const result={version:1,exported_at:new Date().toISOString(),dataset:data.summary,notes:'Human exclusion statuses are proposals. This export does not change any evaluation manifest.',items:data.items.map(item=>{
  const review=data.reviews[item.id]||{status:'unreviewed',note:''},note=draft(item);
  return {id:item.id,group_id:item.group_id,membership:item.membership,source_exclusion_reason:item.exclusion_reason,target:item.target,image_sha256:item.image_sha256,actual_sha256:item.actual_sha256,automatic_flags:item.flags,review:{...review,...(note!==null&&note!==review.note?{note,is_unsaved_draft:true}:{})}};
 })};
 const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'})),link=document.createElement('a');link.href=url;link.download=state.key+'-review-'+data.summary.manifest_sha256.slice(0,8)+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$('library').onclick=e=>{const b=e.target.closest('[data-dataset]');if(b)loadDataset(b.dataset.dataset);};
$('grid').onclick=e=>{const b=e.target.closest('[data-sample]');if(b)selectItem(b.dataset.sample);};
for(const id of ['search','cal-min','cal-max'])$(id).addEventListener('input',()=>applyFilters());
for(const id of ['membership','review-state','flag-filter','sort'])$(id).addEventListener('change',()=>applyFilters());
$('clear').onclick=()=>{resetControls();applyFilters();};$('group-filter').onclick=()=>{state.group=null;applyFilters();};
$('previous').onclick=()=>{state.page--;renderGrid();};$('next').onclick=()=>{state.page++;renderGrid();};$('export').onclick=exportReview;
document.addEventListener('keydown',e=>{
 if(!state.data)return;
 if((e.ctrlKey||e.metaKey)&&e.key==='Enter'){e.preventDefault();saveReview(status(state.data.items.find(i=>i.id===state.selected)));return;}
 if(/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)||e.ctrlKey||e.metaKey||e.altKey)return;
 const idx=state.items.findIndex(i=>i.id===state.selected);
 if(e.key==='j'||e.key==='ArrowRight'){e.preventDefault();if(idx<state.items.length-1)selectItem(state.items[idx+1].id);}
 if(e.key==='k'||e.key==='ArrowLeft'){e.preventDefault();if(idx>0)selectItem(state.items[idx-1].id);}
 if(e.key==='r')saveReview('reviewed');if(e.key==='f')saveReview('flagged');
});
async function init(){try{const response=await fetch('/api/datasets');if(!response.ok)throw Error('Could not load dataset library');state.library=await response.json();if(!state.library.length)throw Error('No datasets configured');const params=new URLSearchParams(location.search),requested=params.get('dataset');const first=state.library.find(d=>d.id===requested)||state.library.find(d=>d.available)||state.library[0];await loadDataset(first.id,params.get('sample'),params.get('membership'));}catch(error){$('scope').textContent=error.message;toast(error.message);}}
init();
