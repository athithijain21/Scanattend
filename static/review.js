(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const roster = window.ROSTER;
  const byId = Object.fromEntries(roster.map((s) => [s.id, s]));

  // one item per row on the sheet + one per roster student not found on it
  const items = window.SCAN.rows.map((r) => ({
    kind: "row", student_id: r.student_id, suggested: r.mark, confidence: r.confidence,
    reasons: r.reasons || [], img: r.mark_img, rowimg: r.row_img, usn_read: r.usn_read,
    feature: r.feature, method: r.match_method,
    needs: !!r.flagged && !window.ALREADY,
    status: r.flagged && !window.ALREADY ? null : r.mark,
  }));
  for (const m of window.SCAN.missing || []) {
    items.push({ kind: "missing", student_id: m.id, suggested: null, confidence: 0,
                 reasons: ["Not found on the sheet"], needs: true, status: null });
  }
  let filter = "all";

  function counts() {
    let p = 0, a = 0, qn = 0;
    for (const it of items) {
      if (it.status === "P") p++; else if (it.status === "AB") a++;
      if (it.status == null || it.student_id == null) qn++;
    }
    $("cP").textContent = p; $("cAB").textContent = a; $("cQ").textContent = qn;
    const dups = dupIds();
    $("save").disabled = qn > 0 || dups.size > 0;
    $("hint").textContent = dups.size ? "Two rows point to the same student – fix the highlighted rows."
      : qn ? `${qn} row${qn > 1 ? "s" : ""} still need${qn > 1 ? "" : "s"} your decision.`
      : "All marked. Save to finish.";
  }
  function dupIds() {
    const seen = new Set(), d = new Set();
    for (const it of items) if (it.student_id != null && it.status != null) {
      if (seen.has(it.student_id)) d.add(it.student_id); seen.add(it.student_id);
    }
    return d;
  }

  function studentPicker(i, it) {
    const used = new Set(items.filter((x, j) => j !== i && x.student_id != null).map((x) => x.student_id));
    const opts = roster.map((s) => `<option value="${s.id}" ${s.id === it.student_id ? "selected" : ""}>` +
      `${esc(s.usn)} – ${esc(s.name)}${used.has(s.id) && s.id !== it.student_id ? " (already used)" : ""}</option>`).join("");
    return `<select data-pick="${i}"><option value="">— choose student —</option>${opts}
            <option value="skip">Not a student row (ignore)</option></select>`;
  }

  function draw() {
    const dups = dupIds();
    const html = items.map((it, i) => {
      if (it.ignored) return "";
      if (filter === "flag" && !it.needs) return "";
      if (filter === "AB" && it.status !== "AB") return "";
      const st = byId[it.student_id];
      const fixedMatch = st && !String(it.method || "").startsWith("usn") && it.kind === "row";
      const who = st && !fixedMatch
        ? `<b>${esc(st.name)}</b><span class="mono small muted">${esc(st.usn)}</span>`
        : `${st ? `<b>${esc(st.name)}</b>` : ""}${studentPicker(i, it)}<div class="small muted">Read: <span class="mono">${esc(it.usn_read || "—")}</span></div>`;
      const img = it.img ? `<img class="crop${window.COUNT ? " wide" : ""}" src="${it.img}" data-big="${i}" alt="mark"
                               title="${window.COUNT ? "Last few days; today's cell is outlined" : ""}">`
        : `<span class="small muted">${it.kind === "missing" ? "not on sheet" : ""}</span>`;
      const pct = Math.round((it.confidence || 0) * 100);
      // don't offer a guess for scribbled / blank cells – the faculty must decide
      const unreadable = it.reasons.some((r) => !/^Low confidence|^USN|matched by|not in class list/.test(r));
      if (unreadable) it.suggested = null;
      const shown = it.suggested === "AB" ? (window.ABSENT || "AB") : it.suggested;
      const sugg = it.suggested ? `Looks like <b>${shown}</b> · ${pct}%` : "";
      const cls = [it.needs ? (it.status == null || it.student_id == null ? "flag" : "done") : "",
                   dups.has(it.student_id) ? "flag" : ""].join(" ");
      return `<div class="rv ${cls}">
        <div class="n muted">${st ? st.sl_no : "?"}</div>
        <div class="who">${who}${it.reasons.length ? `<div class="reason">⚠ ${esc(it.reasons.join(" · "))}</div>` : ""}</div>
        <div class="im">${img}</div>
        <div class="tg"><div class="toggle">
          <button class="P ${it.status === "P" ? "on" : ""}" data-set="${i}" data-v="P">P</button>
          <button class="AB ${it.status === "AB" ? "on" : ""}" data-set="${i}" data-v="AB">${window.ABSENT || "AB"}</button></div></div>
        <div class="cf small muted">${sugg}${it.suggested ? `<div class="conf ${pct < 60 ? "low" : ""}"><i style="width:${pct}%"></i></div>` : ""}</div>
      </div>`;
    }).join("");
    $("list").innerHTML = html || `<div class="empty">Nothing here.</div>`;
    counts();
  }

  $("list").addEventListener("click", (e) => {
    const b = e.target.closest("[data-set]");
    if (b) {
      const it = items[+b.dataset.set];
      it.status = b.dataset.v;
      it.touched = true;
      draw();
      return;
    }
    const im = e.target.closest("[data-big]");
    if (im) {
      const it = items[+im.dataset.big];
      $("lbimg").src = it.rowimg || it.img;
      $("lb").classList.add("on");
    }
  });
  $("list").addEventListener("change", (e) => {
    const sel = e.target.closest("[data-pick]");
    if (!sel) return;
    const it = items[+sel.dataset.pick];
    if (sel.value === "skip") { it.ignored = true; it.student_id = null; }
    else {
      it.student_id = sel.value ? +sel.value : null;
      it.method = "manual-pick";
      // if this student was listed as "missing", drop that placeholder
      const k = items.findIndex((x) => x.kind === "missing" && x.student_id === it.student_id);
      if (k >= 0) items.splice(k, 1);
    }
    draw();
  });
  $("lb").onclick = () => $("lb").classList.remove("on");
  document.querySelectorAll(".filters button").forEach((b) => b.onclick = () => {
    document.querySelectorAll(".filters button").forEach((x) => x.classList.remove("on"));
    b.classList.add("on"); filter = b.dataset.f; draw();
  });

  $("save").onclick = async () => {
    const live = items.filter((it) => !it.ignored);
    const entries = live.map((it) => ({
      student_id: it.student_id, status: it.status,
      source: it.kind === "missing" ? "manual" : (it.needs || it.touched) ? "verified" : "auto",
      confidence: it.needs || it.touched ? 1 : it.confidence,
    }));
    // what the recogniser can learn from: the faculty's final label for each mark image
    const samples = live.filter((it) => it.feature && it.status && (it.needs || it.touched || it.confidence > 0.9))
      .map((it) => ({ label: it.status, feature: it.feature }));
    $("save").disabled = true; $("save").textContent = "Saving…";
    try {
      const r = await fetch(window.SAVE_URL, { method: "POST", headers: { "Content-Type": "application/json" },
                                               body: JSON.stringify({ entries, samples }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || "Could not save");
      location.href = j.url;
    } catch (e) {
      alert(e.message);
      $("save").textContent = "Save attendance";
      counts();
    }
  };
  draw();
})();
