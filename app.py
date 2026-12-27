"""
Arrangr web app.

    pip install -r requirements.txt
    python app.py            -> open http://127.0.0.1:5000

Upload an MP3 (or WAV/FLAC/M4A/OGG), wait for the analysis, then preview the
a cappella score (Solo + SATB / SSAA / TTBB, or the group alone) and download the MusicXML.
"""
import os
import threading
import traceback
import uuid

from flask import Flask, abort, jsonify, request, send_file

from arrangr import Options, run

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "arrangr_output")
os.makedirs(WORK, exist_ok=True)
ALLOWED = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024
JOBS: dict[str, dict] = {}


def _work(job_id: str, audio: str, out: str, opts: Options):
    job = JOBS[job_id]
    try:
        job["summary"] = run(audio, out, opts, log=lambda s: job["log"].append(s))
        job["state"] = "done"
    except Exception as e:  # report the failure to the page instead of dying silently
        job["state"] = "error"
        job["error"] = f"{type(e).__name__}: {e}"
        job["log"].append(traceback.format_exc(limit=3))


@app.post("/api/arrange")
def arrange():
    f = request.files.get("audio")
    if not f or not f.filename:
        return jsonify(error="Choose an audio file first."), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED:
        return jsonify(error=f"Unsupported file type {ext}."), 400
    job_id = uuid.uuid4().hex[:12]
    audio = os.path.join(WORK, job_id + ext)
    f.save(audio)
    base = os.path.splitext(os.path.basename(f.filename))[0]
    safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in base).strip() or "arrangement"
    ens = request.form.get("ensemble", "SATB")
    out = os.path.join(WORK, f"{job_id}_{safe}_{ens}.musicxml")

    def num(name, cast):
        v = request.form.get(name, "").strip()
        return cast(v) if v else None

    meter = request.form.get("meter", "auto")
    opts = Options(beats_per_bar=None if meter == "auto" else int(meter),
                   ensemble=ens,
                   solo=not request.form.get("no_solo"),
                   level=request.form.get("level", "medium"),
                   feel=request.form.get("feel", "auto"),
                   vp=bool(request.form.get("vp")),
                   genre=request.form.get("genre", "auto"),
                   key_lift=request.form.get("key_lift", "auto"),
                   chord_rhythm=request.form.get("chords", "auto"),
                   transpose=num("transpose", int) or 0,
                   solo_start_seconds=num("solo_start", float),
                   solo_gating="off" if request.form.get("no_gating") else "auto",
                   title=request.form.get("title") or safe.replace("_", " ").title())
    lyrics_text = (request.form.get("lyrics_text") or "").strip()
    if request.form.get("no_lyrics"):
        opts.lyrics = "off"
    elif lyrics_text:
        lp = os.path.join(WORK, job_id + "_lyrics.txt")
        with open(lp, "w", encoding="utf-8") as fh:
            fh.write(lyrics_text)
        opts.lyrics = lp
    JOBS[job_id] = {"state": "running", "log": [], "out": out, "name": f"{safe}_{ens}.musicxml"}
    threading.Thread(target=_work, args=(job_id, audio, out, opts), daemon=True).start()
    return jsonify(job=job_id)


@app.get("/api/status/<job_id>")
def status(job_id):
    job = JOBS.get(job_id) or abort(404)
    return jsonify(state=job["state"], log=job["log"], summary=job.get("summary"), error=job.get("error"))


@app.get("/api/file/<job_id>")
def file(job_id):
    job = JOBS.get(job_id) or abort(404)
    if job["state"] != "done":
        abort(409)
    as_dl = request.args.get("download") == "1"
    return send_file(job["out"], as_attachment=as_dl, download_name=job["name"],
                     mimetype="application/vnd.recordare.musicxml+xml")


@app.get("/api/svg/<job_id>")
def svg(job_id):
    job = JOBS.get(job_id) or abort(404)
    if job["state"] != "done":
        abort(409)
    try:
        import verovio
    except ImportError:
        return jsonify(pages=[], note="pip install verovio to see a preview")
    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": 2100, "scale": 38, "adjustPageHeight": True, "footer": "none",
                   "breaks": "auto"})
    tk.loadFile(job["out"])
    return jsonify(pages=[tk.renderToSVG(i) for i in range(1, tk.getPageCount() + 1)])


@app.get("/")
def index():
    return PAGE


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Arrangr: a cappella arranger</title>
<style>
 :root{--ink:#1d2330;--muted:#5d6678;--line:#d9dde5;--accent:#2f5d8a;--bg:#f6f4ef;--card:#fff}
 *{box-sizing:border-box} body{margin:0;font:16px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);background:var(--bg)}
 header{padding:28px 32px 8px} h1{margin:0;font-size:26px;letter-spacing:-.01em} header p{margin:4px 0 0;color:var(--muted)}
 main{display:grid;grid-template-columns:340px 1fr;gap:24px;padding:16px 32px 40px}
 @media(max-width:900px){main{grid-template-columns:1fr}}
 .card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px}
 label{display:block;font-size:13px;font-weight:600;color:var(--muted);margin:14px 0 4px}
 input,select{width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:6px;font:inherit;background:#fff}
 input[type=checkbox]{width:auto;margin-right:6px} .row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
 .drop{border:2px dashed var(--line);border-radius:8px;padding:22px;text-align:center;color:var(--muted);cursor:pointer}
 .drop.has{border-color:var(--accent);color:var(--ink)}
 button{margin-top:18px;width:100%;padding:11px;border:0;border-radius:6px;background:var(--accent);color:#fff;font:600 15px system-ui;cursor:pointer}
 button:disabled{opacity:.5;cursor:default} .hint{font-size:12px;color:var(--muted);margin-top:4px}
 #log{font:13px ui-monospace,monospace;color:var(--muted);white-space:pre-wrap;min-height:20px}
 table{border-collapse:collapse;width:100%;font-size:14px;margin-top:10px} td,th{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left}
 .facts{display:flex;flex-wrap:wrap;gap:8px 20px;font-size:15px} .facts b{font-weight:600}
 .chords{font:13px ui-monospace,monospace;line-height:1.9;margin-top:10px} .chords span{display:inline-block;min-width:74px;border-left:1px solid var(--line);padding-left:6px}
 #score svg{width:100%;height:auto;background:#fff} .err{color:#a33}
 a.dl{display:inline-block;margin-top:12px;padding:9px 14px;background:var(--accent);color:#fff;border-radius:6px;text-decoration:none;font-weight:600}
 .empty{color:var(--muted);text-align:center;padding:60px 0}
</style></head><body>
<header><h1>Arrangr</h1><p>Upload a song. Get an a cappella arrangement (Solo + SATB, SSAA or TTBB, or the group alone) as MusicXML (opens in MuseScore, Finale, Sibelius, Dorico, Noteflight).</p></header>
<main>
 <form class="card" id="f">
  <div class="drop" id="drop">Drop an MP3 here or click to choose<input type="file" id="audio" name="audio" accept="audio/*" hidden></div>
  <label>Title</label><input name="title" placeholder="Defaults to the file name">
  <div class="row">
   <div><label>Group</label><select name="ensemble"><option>SATB</option><option>SSAA</option><option>TTBB</option></select></div>
   <div><label>Level</label><select name="level"><option value="easy">Easy</option><option value="medium" selected>Medium</option><option value="advanced">Advanced</option></select></div>
  </div>
  <label style="font-weight:400;color:var(--ink)"><input type="checkbox" name="no_solo">No soloist (the top voice sings the tune)</label>
  <label style="font-weight:400;color:var(--ink)"><input type="checkbox" name="vp">We have a beatboxer (write a vocal-percussion part)</label>
  <label>Groove feel</label><select name="feel"><option value="auto">Detect</option><option value="straight">Straight</option><option value="triplet">Triplet (12/8, shuffle)</option></select>
  <div class="hint">Triplets are only written where the band really swings.</div>
  <div class="row">
   <div><label>Time signature</label><select name="meter"><option value="auto">Detect</option><option value="4">4/4</option><option value="3">3/4</option></select></div>
   <div><label>Transpose (semitones)</label><input name="transpose" type="number" min="-12" max="12" value="0"></div>
  </div>
  <div class="row">
   <div><label>Genre</label><select name="genre"><option value="auto">Detect</option><option value="hiphop">Hip-hop / rap</option><option value="pop">Pop</option><option value="rock">Rock</option><option value="rnb">R&amp;B / soul</option><option value="latin">Latin</option><option value="country">Country</option><option value="edm">Electronic / EDM</option></select></div>
   <div><label>Final-chorus key change</label><select name="key_lift"><option value="auto">Auto</option><option value="off">Off</option><option value="1">Up a half step</option><option value="2">Up a whole step</option></select></div>
  </div>
  <label>Lyrics (optional)</label><textarea name="lyrics_text" rows="4" style="width:100%;padding:8px;border:1px solid var(--line);border-radius:6px;font:inherit" placeholder="Paste the lyrics, one sung line per line (or .lrc lines with [mm:ss] times). Leave empty to listen for them automatically (needs faster-whisper)."></textarea>
  <label style="font-weight:400;color:var(--ink)"><input type="checkbox" name="no_lyrics">No lyrics</label>
  <label>Chord changes</label><select name="chords"><option value="auto">Follow the recording</option><option value="song">Every change, even 1-beat chords</option><option value="simple">Simplified (max 2 per bar)</option></select>
  <label>Singer enters at (seconds)</label><input name="solo_start" type="number" step="0.1" min="0" placeholder="Detect automatically">
  <div class="hint">Use this if the solo starts too early or too late.</div>
  <label style="font-weight:400;color:var(--ink)"><input type="checkbox" name="no_gating">Give the soloist every melody note (no intro rests)</label>
  <button id="go" disabled>Arrange</button>
  <div id="log" style="margin-top:14px"></div>
 </form>
 <section class="card">
  <div id="result" class="empty">Your score will appear here.</div>
  <div id="score"></div>
 </section>
</main>
<script>
const $=s=>document.querySelector(s), drop=$('#drop'), inp=$('#audio');
drop.onclick=()=>inp.click();
drop.ondragover=e=>{e.preventDefault();drop.classList.add('has')};
drop.ondrop=e=>{e.preventDefault();inp.files=e.dataTransfer.files;pick()};
inp.onchange=pick;
function pick(){ if(inp.files.length){drop.textContent=inp.files[0].name;drop.classList.add('has');$('#go').disabled=false} }
$('#f').onsubmit=async e=>{
  e.preventDefault(); const fd=new FormData($('#f')); fd.set('audio',inp.files[0]);
  $('#go').disabled=true; $('#log').textContent='Uploading…'; $('#score').innerHTML='';
  $('#result').className='empty'; $('#result').textContent='Working… a 4-minute song takes about a minute.';
  const r=await fetch('/api/arrange',{method:'POST',body:fd}); const j=await r.json();
  if(!r.ok){$('#log').innerHTML='<span class=err>'+j.error+'</span>';$('#go').disabled=false;return}
  poll(j.job);
};
async function poll(id){
  const j=await (await fetch('/api/status/'+id)).json();
  $('#log').textContent=j.log.filter(l=>!l.startsWith('Traceback')).join('\\n');
  if(j.state==='running') return setTimeout(()=>poll(id),900);
  $('#go').disabled=false;
  if(j.state==='error'){$('#result').innerHTML='<p class=err>'+j.error+'</p>';return}
  show(id,j.summary);
}
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function show(id,s){
  let h='<h2 style="margin:0 0 8px">'+esc(s.title)+'</h2><div class=facts><span><b>Key</b> '+esc(s.key)+'</span><span><b>Time</b> '+s.time_signature+
   '</span><span><b>Tempo</b> ~'+Math.round(s.tempo_bpm)+' BPM</span><span><b>Bars</b> '+s.bars+'</span><span><b>Genre</b> '+esc(s.genre_name)+(s.genre_chosen_by==='detected'?' (detected)':'')+'</span><span><b>Tune</b> '+s.solo_notes+' notes, '+esc(s.solo_voice)+'</span></div>';
  if(s.key_changes.length>1) h+='<p style="margin:8px 0 0">'+s.key_changes.slice(1).map(k=>'Key change at bar '+k.bar+' to <b>'+esc(k.key)+'</b> ('+esc(k.source)+')').join('<br>')+(s.key_lift?' via '+esc(s.key_lift.pivot_chord):'')+'</p>';
  if(!s.key_lift && s.key_lift_skipped) h+='<p style="margin:4px 0 0;color:#666">No final-chorus lift: '+esc(s.key_lift_skipped)+'</p>';
  (s.key_change_anchors||[]).forEach(a=>{var b=[];if(a.anchor)b.push(esc(a.anchor.voice)+' anchor on '+esc(a.anchor.note));if(a.bass_walk)b.push('bass walks into the new root');if(b.length)h+='<p style="margin:4px 0 0">Bar '+a.bar+' into '+esc(a.to)+': '+b.join(', ')+'</p>';});
  h+='<p style="margin:8px 0 0"><b>'+(s.solo?'Solo + ':'')+esc(s.ensemble)+'</b>, '+esc(s.level)+' level</p>';
  h+='<table><tr><th>Bars</th><th>Section</th><th>Choir</th><th>Dynamic</th></tr>'+s.sections.filter(x=>x.choir!=='tacet').map(x=>
   '<tr><td>'+x.bars+'</td><td>'+esc(x.label)+(x.note?' <i style="color:var(--muted)">('+esc(x.note)+')</i>':'')+'</td><td>'+esc(x.choir)+' ("'+esc(x.vowel)+'"), '+esc(x.bass)+(x.feel==='triplet'?', triplet feel':'')+'</td><td><i>'+x.dynamic+'</i></td></tr>').join('')+'</table>';
  if(s.lyrics&&s.lyrics.source) h+='<p style="margin:8px 0 0"><b>Lyrics</b> from '+esc(s.lyrics.source)+'</p>';
  else if(s.lyrics&&s.lyrics.hint) h+='<p class=hint>No lyrics: '+esc(s.lyrics.hint)+' to have them written under the solo.</p>';
  if(s.rap_sections&&s.rap_sections.length) h+='<p style="margin:8px 0 0"><b>Rap</b> (written as rhythm, x noteheads): bars '+esc(s.rap_sections.join(', '))+'</p>';
  if(s.ear_candy.length) h+='<p style="margin:12px 0 0"><b>Ear candy</b><br>'+s.ear_candy.map(c=>'bar '+c.bar+': '+esc(c.what)).join('<br>')+'</p>';
  h+='<div class=chords>'+s.chords_by_bar.map((c,i)=>'<span>'+(i+1)+' '+esc(c)+'</span>').join('')+'</div>';
  h+='<a class=dl href="/api/file/'+id+'?download=1">Download MusicXML</a>';
  $('#result').className=''; $('#result').innerHTML=h; render(id);
}
async function render(id){
  const j=await (await fetch('/api/svg/'+id)).json();
  $('#score').innerHTML=j.pages.length?j.pages.join(''):'<p class=hint>'+(j.note||'No preview')+'. Open the file in MuseScore (free) to see and hear it.</p>';
}
</script></body></html>"""

if __name__ == "__main__":
    print("Arrangr running: open http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
