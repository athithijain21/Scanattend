(() => {
  const $ = (id) => document.getElementById(id);
  if (!$("go")) return;
  const photos = [];   // Blob[]
  const HELP = {
    pab: "Students' marks are P (present) or AB (absent).",
    pa: "Students' marks are P (present) or A (absent).",
    count: "Running count: each present day the student's number goes up by one (1, 2, 3 …); " +
           "an absent day is an A or the same number again. Photograph the open register with both pages.",
  };
  function syncScheme() {
    const sch = $("mark_scheme").value;
    if (sch === "count") $("layout").value = "register";
    $("layout").disabled = sch === "count";
    const reg = $("layout").value === "register";
    $("datecolbox").style.display = reg ? "" : "none";
    $("advbox").style.display = reg ? "none" : "";
    $("schemehelp").textContent = HELP[sch] || "";
  }
  function fromClass() {
    const o = $("class_id").selectedOptions[0];
    if (!o) return;
    $("mark_scheme").value = o.dataset.scheme || "pab";
    $("layout").value = o.dataset.layout || "sheet";
    syncScheme();
  }
  $("class_id").onchange = fromClass;
  $("mark_scheme").onchange = syncScheme;
  $("layout").onchange = syncScheme;
  fromClass();
  let stream = null, track = null;

  function render() {
    const box = $("thumbs");
    box.innerHTML = "";
    photos.forEach((b, i) => {
      const d = document.createElement("div");
      d.className = "t";
      const im = document.createElement("img");
      im.src = URL.createObjectURL(b);
      const x = document.createElement("button");
      x.textContent = "×";
      x.title = "Remove";
      x.onclick = () => { photos.splice(i, 1); render(); };
      d.append(im, x);
      box.append(d);
    });
    $("go").disabled = photos.length === 0;
    $("nothumbs").style.display = photos.length ? "none" : "";
    $("count").textContent = photos.length ? `(${photos.length} page${photos.length > 1 ? "s" : ""})` : "";
  }

  function addFiles(list) {
    for (const f of list) if (f.type.startsWith("image/")) photos.push(f);
    render();
  }
  $("file_cam").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };
  $("file_gal").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };

  // ---------------- live camera
  async function startCam() {
    if (!navigator.mediaDevices?.getUserMedia) {
      $("camnote").innerHTML = "<b>This browser can't open the camera here.</b> Use “Phone camera” instead " +
        "(the live camera needs https:// or localhost).";
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 3840 }, height: { ideal: 2160 } },
        audio: false,
      });
    } catch (e) {
      $("camnote").innerHTML = `<b>Camera blocked:</b> ${e.message}. Allow camera access, or use “Phone camera”.`;
      return;
    }
    track = stream.getVideoTracks()[0];
    $("video").srcObject = stream;
    $("camwrap").style.display = "";
    $("shutrow").style.display = "flex";
    $("camtoggle").textContent = "Stop camera";
    sharpLoop();
  }
  function stopCam() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = track = null;
    $("camwrap").style.display = "none";
    $("shutrow").style.display = "none";
    $("camtoggle").textContent = "Start camera";
  }
  $("camtoggle").onclick = () => (stream ? stopCam() : startCam());

  // quick on-device sharpness check so faculty know when to tap
  const probe = document.createElement("canvas");
  function sharpLoop() {
    if (!stream) return;
    const v = $("video");
    if (v.videoWidth) {
      probe.width = 160; probe.height = Math.round(160 * v.videoHeight / v.videoWidth);
      const c = probe.getContext("2d", { willReadFrequently: true });
      c.drawImage(v, 0, 0, probe.width, probe.height);
      const d = c.getImageData(0, 0, probe.width, probe.height).data;
      let s = 0, n = 0, bright = 0;
      for (let y = 1; y < probe.height - 1; y += 2) for (let x = 1; x < probe.width - 1; x += 2) {
        const i = (y * probe.width + x) * 4, g = d[i + 1];
        const lap = 4 * g - d[i - 3] - d[i + 5] - d[i - probe.width * 4 + 1] - d[i + probe.width * 4 + 1];
        s += lap * lap; n++; bright += g;
      }
      const sharp = s / n, light = bright / n;
      $("camhint").textContent = light < 70 ? "Too dark – move to better light"
        : sharp < 90 ? "Hold steady…" : "Looks good – tap the button";
    }
    setTimeout(sharpLoop, 400);
  }

  $("shutter").onclick = async () => {
    let blob = null;
    try {
      if (window.ImageCapture && track) blob = await new ImageCapture(track).takePhoto();
    } catch (_) { blob = null; }
    if (!blob) {
      const v = $("video"), c = $("canvas");
      c.width = v.videoWidth; c.height = v.videoHeight;
      c.getContext("2d").drawImage(v, 0, 0);
      blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.92));
    }
    photos.push(blob);
    render();
    const w = $("camwrap"); w.style.outline = "4px solid #fff";
    setTimeout(() => (w.style.outline = ""), 150);
  };

  // ---------------- send to server
  async function send(force) {
    const fd = new FormData();
    fd.append("class_id", $("class_id").value);
    fd.append("date", $("date").value);
    fd.append("period", $("period").value);
    fd.append("mark_scheme", $("mark_scheme").value);
    fd.append("layout", $("layout").value);
    if ($("layout").value === "register") {
      const dc = $("date_col").value.trim();
      if (dc) fd.append("date_col", dc);
    } else if ($("mark_col").value) fd.append("mark_col", $("mark_col").value);
    if (force) fd.append("force", "1");
    photos.forEach((b, i) => fd.append("image", b, `page${i + 1}.jpg`));
    $("err").style.display = "none";
    $("progress").classList.add("on");
    $("go").disabled = true;
    const msgs = ["Straightening the photo and finding the table", "Reading USNs",
                  "Reading the marks", "Matching with the class list"];
    let k = 0;
    const t = setInterval(() => ($("pmsg").textContent = msgs[++k % msgs.length]), 2500);
    try {
      const r = await fetch("/api/scan", { method: "POST", body: fd });
      const j = await r.json().catch(() => ({ error: "Server error" }));
      if (r.status === 409 && j.conflict) {
        if (confirm(j.error + "\n\nScan again and replace it? You'll need to upload again.")) return send(true);
        throw new Error(j.error);
      }
      if (!r.ok) throw new Error(j.error || "Something went wrong");
      stopCam();
      location.href = j.review_url;
    } catch (e) {
      $("err").textContent = e.message;
      $("err").style.display = "";
    } finally {
      clearInterval(t);
      $("progress").classList.remove("on");
      $("go").disabled = photos.length === 0;
    }
  }
  $("go").onclick = () => send(false);
})();
