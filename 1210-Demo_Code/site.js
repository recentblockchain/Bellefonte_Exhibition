const ASSET_BASE = "./mindscape_outputs";

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
    else node.setAttribute(k, v);
  }
  for (const child of children) node.appendChild(child);
  return node;
}

function setVideoSources(video, mp4, onFailure) {
  const webm = mp4.replace(/\.mp4$/, ".webm");
  const fallback = el("source", { src: `${ASSET_BASE}/${webm}`, type: 'video/webm; codecs="vp8, vorbis"' });
  if (onFailure) {
    fallback.addEventListener("error", () => {
      if (video.contains(fallback)) onFailure();
    });
  }
  video.replaceChildren(
    el("source", { src: `${ASSET_BASE}/${mp4}`, type: 'video/mp4; codecs="avc1.640028, mp4a.40.2"' }),
    fallback,
  );
}

function panel({ name, mp4, wav, scoreCsv, composer, reference, thumbs = [] }) {
  const actions = el("div", { class: "panel__actions" }, [
    el("a", { href: `${ASSET_BASE}/${mp4}`, download: "" }, [document.createTextNode("MP4")]),
    el("a", { href: `${ASSET_BASE}/${mp4.replace(/\.mp4$/, ".webm")}`, download: "" }, [document.createTextNode("WebM")]),
    el("a", { href: `${ASSET_BASE}/${wav}`, download: "" }, [document.createTextNode("WAV")]),
    el("a", { href: `${ASSET_BASE}/${scoreCsv}`, download: "" }, [document.createTextNode("Score CSV")]),
  ]);

  const head = el("div", { class: "panel__head" }, [
    el("h3", {}, [document.createTextNode(name)]),
    actions,
  ]);

  const video = el("video", { controls: "", preload: "metadata" });
  setVideoSources(video, mp4);
  const fullscreen = el("button", {
    class: "panel__fullscreen",
    type: "button",
    onClick: () => {
      if (video.requestFullscreen) video.requestFullscreen();
    },
  }, [document.createTextNode("Open fullscreen")]);
  const media = el("div", { class: "panel__media" }, [video, fullscreen]);

  const mapping = el("div", { class: "panel__mapping" }, [
    el("div", { class: "panel__mapping-meta" }, [
      document.createTextNode(`${composer} · visual reference: ${reference}`),
    ]),
    el("div", { class: "panel__flow" }, [
      el("span", {}, [document.createTextNode("DATA")]),
      el("span", {}, [document.createTextNode("→ SOUND")]),
      el("span", {}, [document.createTextNode("→ IMAGE")]),
    ]),
    el("div", { class: "panel__rules" }, [
      el("span", {}, [document.createTextNode("Stress → pitch → colour")]),
      el("span", {}, [document.createTextNode("CLI/CENI → amplitude → strokes")]),
      el("span", {}, [document.createTextNode("Burnout → rhythm → nodes")]),
    ]),
  ]);

  const thumbsWrap = el(
    "div",
    { class: "panel__thumbs" },
    thumbs.map((t) => {
      const href = `${ASSET_BASE}/${t}`;
      const im = el("img", { loading: "lazy", src: href, alt: `${name} frame` });
      return el("a", { href, target: "_blank", rel: "noreferrer" }, [im]);
    }),
  );

  return el("article", { class: "panel" }, [head, media, mapping, thumbsWrap]);
}

function dl({ title, file }) {
  const href = `${ASSET_BASE}/${file}`;
  return el("a", { class: "dl", href, download: "" }, [
    el("div", { class: "dl__title" }, [document.createTextNode(title)]),
    el("div", { class: "dl__meta" }, [document.createTextNode(file.endsWith(".gz") ? "CSV.GZ" : "CSV")]),
  ]);
}

const expressionism = [
  {
    name: "Mark Rothko",
    mp4: "behavioral_expressionism_rothko.mp4",
    wav: "behavioral_expressionism_rothko.wav",
    scoreCsv: "behavioral_expressionism_rothko_score.csv",
    composer: "Morton Feldman",
    reference: "Animated Geometric Heatmap Mosaic",
    thumbs: ["behavioral_expressionism_rothko_mid.png", "behavioral_expressionism_rothko_end.png"],
  },
  {
    name: "Lee Krasner",
    mp4: "behavioral_expressionism_krasner.mp4",
    wav: "behavioral_expressionism_krasner.wav",
    scoreCsv: "behavioral_expressionism_krasner_score.csv",
    composer: "Philip Glass",
    reference: "Vibrant Geometric Stained Glass Lattice",
    thumbs: ["behavioral_expressionism_krasner_mid.png", "behavioral_expressionism_krasner_end.png"],
  },
  {
    name: "Jackson Pollock",
    mp4: "behavioral_expressionism_pollock.mp4",
    wav: "behavioral_expressionism_pollock.wav",
    scoreCsv: "behavioral_expressionism_pollock_score.csv",
    composer: "Jackson Pollock",
    reference: "Fiery Neural Network Constellation",
    thumbs: ["behavioral_expressionism_pollock_mid.png", "behavioral_expressionism_pollock_end.png"],
  },
];

const downloads = [
  { title: "Twin dataset", file: "mindscape_twin_dataset.csv" },
  { title: "Synthetic dataset", file: "mindscape_synthetic_dataset.csv.gz" },
  { title: "Mark Rothko sections", file: "behavioral_expressionism_rothko_sections.csv" },
  { title: "Lee Krasner sections", file: "behavioral_expressionism_krasner_sections.csv" },
  { title: "Jackson Pollock sections", file: "behavioral_expressionism_pollock_sections.csv" },
];

const exhibitionAll = [
  {
    group: "expressionism",
    title: "Mark Rothko",
    subtitle: "Behavioral Expressionism · 5-minute data-sound-image composition",
    series: "MARK ROTHKO · ORIGINAL SYNTHETIC ART",
    file: "behavioral_expressionism_rothko_mid.png",
    mp4: "behavioral_expressionism_rothko.mp4",
    wav: "behavioral_expressionism_rothko.wav",
  },
  {
    group: "expressionism",
    title: "Lee Krasner",
    subtitle: "Behavioral Expressionism · 5-minute data-sound-image composition",
    series: "LEE KRASNER · ORIGINAL SYNTHETIC ART",
    file: "behavioral_expressionism_krasner_mid.png",
    mp4: "behavioral_expressionism_krasner.mp4",
    wav: "behavioral_expressionism_krasner.wav",
  },
  {
    group: "expressionism",
    title: "Jackson Pollock",
    subtitle: "Behavioral Expressionism · 5-minute data-sound-image composition",
    series: "JACKSON POLLOCK · ORIGINAL SYNTHETIC ART",
    file: "behavioral_expressionism_pollock_mid.png",
    mp4: "behavioral_expressionism_pollock.mp4",
    wav: "behavioral_expressionism_pollock.wav",
  },
];

// ---------------------------------------------------------------------------
// Gallery loudness: even out each soundtrack while it plays, without
// re-rendering the files. Every video's sound is routed through
//   compressor (pulls loud passages down; its built-in makeup gain then lifts
//   the whole signal, so quiet passages come up) -> limiter (catches peaks)
// using the browser's Web Audio API.
//
// Measured on the three soundtracks (400 ms loudness windows):
//   spread (10th-99th percentile)  Rothko 28 -> 21 dB, Krasner 22 -> 13 dB, Pollock 22 -> 14 dB
//   contour kept (1.0 = untouched) Rothko 0.83, Krasner 0.60, Pollock 0.75
//   typical level about 6-7 dB louder; peaks stay at or below -1 dBFS.
// Contour matters where the visuals follow amplitude. For gentler compression
// lower the ratio or raise the threshold; for more, do the opposite.
const LOUDNESS = {
  compressor: { threshold: -34, knee: 12, ratio: 1.8, attack: 0.05, release: 0.5 },
  makeupDb: 0,
  limiter: { threshold: -3, knee: 0, ratio: 20, attack: 0.002, release: 0.15 },
  outputDb: 0,
};

function buildLoudnessChain(ctx, settings = LOUDNESS) {
  const comp = ctx.createDynamicsCompressor();
  const makeup = ctx.createGain();
  const limiter = ctx.createDynamicsCompressor();
  for (const [node, s] of [[comp, settings.compressor], [limiter, settings.limiter]]) {
    node.threshold.value = s.threshold;
    node.knee.value = s.knee;
    node.ratio.value = s.ratio;
    node.attack.value = s.attack;
    node.release.value = s.release;
  }
  makeup.gain.value = 10 ** (settings.makeupDb / 20);
  // Web Audio compressors add their own automatic makeup gain, so the final
  // level is set here (measured so peaks stay below 0 dBFS).
  const trim = ctx.createGain();
  trim.gain.value = 10 ** (settings.outputDb / 20);
  comp.connect(makeup);
  makeup.connect(limiter);
  limiter.connect(trim);
  return { input: comp, output: trim };
}

const gallerySound = (() => {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const sources = new WeakMap();
  let ctx = null;
  let chain = null;

  function wake() {
    if (ctx && ctx.state !== "running") ctx.resume().catch(() => {});
  }

  // Call from a click handler (or any time after the visitor has interacted
  // with the page) before media.play().
  function attach(media) {
    if (!Ctx || sources.has(media)) {
      wake();
      return;
    }
    try {
      if (!ctx) {
        ctx = new Ctx();
        chain = buildLoudnessChain(ctx);
        chain.output.connect(ctx.destination);
        // Browsers can suspend audio (tab switch, device change); bring it back.
        ["pointerdown", "keydown", "touchend"].forEach((type) =>
          document.addEventListener(type, wake, { capture: true, passive: true }));
      }
      const src = ctx.createMediaElementSource(media);
      src.connect(chain.input);
      sources.set(media, src);
    } catch (error) {
      console.warn("Gallery loudness processing unavailable; playing untreated sound.", error);
    }
    wake();
  }

  return {
    attach,
    get state() { return ctx ? ctx.state : "not started"; },   // for checking in the console
  };
})();

function mmss(totalSeconds) {
  const seconds = Math.floor(totalSeconds);
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function initExhibition() {
  const video = document.getElementById("exhibit-video");
  const title = document.getElementById("exhibit-title");
  const sub = document.getElementById("exhibit-subtitle");
  const count = document.getElementById("exhibit-count");
  const series = document.getElementById("exhibit-series");
  const timer = document.getElementById("exhibit-timer");
  const mapping = document.getElementById("exhibit-mapping");
  const status = document.getElementById("exhibit-status");

  const openBtn = document.getElementById("open-exhibition");
  const prevBtn = document.getElementById("exhibit-prev");
  const nextBtn = document.getElementById("exhibit-next");
  const toggleBtn = document.getElementById("exhibit-toggle");
  const muteBtn = document.getElementById("exhibit-mute");
  const fullscreenBtn = document.getElementById("exhibit-fullscreen");
  const autoChk = document.getElementById("exhibit-auto");
  const playlist = document.getElementById("exhibit-playlist");
  if (!video || !playlist) return;

  const stage = document.querySelector(".exhibit__stage");
  const controls = document.querySelector(".exhibit__controls");
  const items = exhibitionAll;
  const information = [document.querySelector(".exhibit__meta"), document.querySelector(".exhibit__caption"), mapping];
  let index = 0;
  let selectionVersion = 0;
  let sourceFailed = false;
  let informationTimeout;
  let informationStartedAt = null;
  let informationRemaining = 10000;
  let informationExpired = false;
  let pointerOverStage = false;
  let touchVisible = false;
  let statusError = false;
  let replayPending = false;
  const minimumDuration = 300;

  function updateTimer() {
    const duration = Number.isFinite(video.duration) ? video.duration : minimumDuration;
    timer.textContent = `${mmss(video.currentTime)} / ${mmss(duration)}`;
  }

  function renderOverlays() {
    const hide = informationExpired && !pointerOverStage && !touchVisible && !stage.querySelector(":focus-visible");
    information.forEach((element) => {
      element.hidden = hide;
    });
    controls.classList.toggle("is-hidden", hide);
    status.hidden = hide && !statusError;
  }

  function setStatus(message, isError = false) {
    status.textContent = message;
    statusError = isError;
    renderOverlays();
  }

  function resetInformation() {
    clearTimeout(informationTimeout);
    informationStartedAt = null;
    informationRemaining = 10000;
    informationExpired = false;
    touchVisible = false;
    renderOverlays();
  }

  function stopInformationTimer() {
    if (informationStartedAt === null) return;
    clearTimeout(informationTimeout);
    informationRemaining = Math.max(0, informationRemaining - (performance.now() - informationStartedAt));
    informationStartedAt = null;
    if (informationRemaining === 0) {
      informationExpired = true;
      pointerOverStage = false;
      renderOverlays();
    }
  }

  function startInformationTimer() {
    if (informationStartedAt !== null || informationRemaining === 0) return;
    informationStartedAt = performance.now();
    informationTimeout = setTimeout(() => {
      stopInformationTimer();
      startInformationTimer();
    }, informationRemaining);
  }

  function play() {
    if (sourceFailed) {
      setStatus("This browser could not load the video. Open this page in Microsoft Edge or Chrome.", true);
      return;
    }
    if (Number.isFinite(video.duration) && video.duration < minimumDuration) {
      setStatus("This artwork is shorter than five minutes and cannot be played in the exhibition.", true);
      return;
    }
    const requestedVersion = selectionVersion;
    gallerySound.attach(video);
    video.play().catch((error) => {
      if (selectionVersion !== requestedVersion || error.name === "AbortError") return;
      setStatus(`Playback could not start: ${error.message}. Press play to try again.`, true);
    });
  }

  function renderPlaylist() {
    playlist.innerHTML = "";
    items.forEach((it, i) => {
      const node = el(
        "button",
        {
          type: "button",
          class: `item${i === index ? " is-active" : ""}`,
          role: "option",
          "aria-selected": i === index ? "true" : "false",
          onClick: () => {
            index = i;
            show(true);
          },
        },
        [
          el("div", { class: "item__idx" }, [document.createTextNode(String(i + 1).padStart(2, "0"))]),
          el("div", { class: "item__text" }, [
            el("div", { class: "item__title" }, [document.createTextNode(it.title)]),
            el("div", { class: "item__sub" }, [document.createTextNode(it.subtitle)]),
          ]),
        ],
      );
      playlist.appendChild(node);
    });
  }

  function show(shouldPlay) {
    const it = items[index];
    selectionVersion += 1;
    sourceFailed = false;
    video.pause();
    video.poster = `${ASSET_BASE}/${it.file}`;
    setVideoSources(video, it.mp4, () => {
      sourceFailed = true;
      video.pause();
      setStatus("This browser could not load the video. Open this page in Microsoft Edge or Chrome.", true);
    });
    video.load();
    resetInformation();
    replayPending = false;
    title.textContent = it.title;
    sub.textContent = it.subtitle;
    series.textContent = it.series;
    count.textContent = `${index + 1} / ${items.length}`;
    setStatus("Press play to start the artwork with sound.");
    updateTimer();
    renderPlaylist();
    if (shouldPlay) play();
  }

  function next(shouldPlay = true) {
    index = (index + 1) % items.length;
    show(shouldPlay);
  }

  function prev() {
    index = (index - 1 + items.length) % items.length;
    show(true);
  }

  openBtn?.addEventListener("click", () => {
    video.muted = false;
    play();
  });
  prevBtn?.addEventListener("click", prev);
  nextBtn?.addEventListener("click", () => next());
  toggleBtn?.addEventListener("click", () => {
    if (video.paused) play();
    else video.pause();
  });
  muteBtn?.addEventListener("click", () => {
    video.muted = !video.muted;
  });
  fullscreenBtn?.addEventListener("click", () => {
    if (stage?.requestFullscreen) {
      stage.requestFullscreen().catch((error) => {
        setStatus(`Fullscreen could not be opened: ${error.message}`, true);
      });
    } else {
      setStatus("Fullscreen is not supported in this browser.", true);
    }
  });
  video.addEventListener("loadedmetadata", () => {
    updateTimer();
    if (!Number.isFinite(video.duration) || video.duration < minimumDuration) {
      video.pause();
      setStatus("This artwork must be at least five minutes long to play in the exhibition.", true);
    }
  });
  video.addEventListener("timeupdate", updateTimer);
  video.addEventListener("play", () => {
    if (replayPending) {
      resetInformation();
      replayPending = false;
    }
    toggleBtn.textContent = "Ⅱ";
    toggleBtn.setAttribute("aria-label", "Pause artwork");
  });
  video.addEventListener("playing", () => {
    startInformationTimer();
    setStatus(video.muted ? "Playing muted." : "Playing synchronized artwork and sound.");
  });
  video.addEventListener("waiting", stopInformationTimer);
  video.addEventListener("seeking", stopInformationTimer);
  video.addEventListener("pause", () => {
    stopInformationTimer();
    toggleBtn.textContent = "▶";
    toggleBtn.setAttribute("aria-label", "Play artwork");
  });
  video.addEventListener("volumechange", () => {
    muteBtn.textContent = video.muted ? "Sound off" : "Sound on";
    muteBtn.setAttribute("aria-label", video.muted ? "Unmute sound" : "Mute sound");
    if (!video.paused) setStatus(video.muted ? "Playing muted." : "Playing synchronized artwork and sound.");
  });
  video.addEventListener("ended", () => {
    stopInformationTimer();
    replayPending = true;
    if (autoChk.checked && Number.isFinite(video.duration) && video.duration >= minimumDuration) next();
    else setStatus("Artwork complete. Press play to replay or select another artwork.");
  });
  video.addEventListener("error", () => {
    stopInformationTimer();
    sourceFailed = true;
    setStatus("The artwork could not be loaded. Check that the MP4 or WebM file is available and supported.", true);
  });

  stage.addEventListener("pointerenter", (event) => {
    if (event.pointerType === "touch") return;
    pointerOverStage = true;
    renderOverlays();
  });
  stage.addEventListener("pointermove", (event) => {
    if (event.pointerType === "touch" || pointerOverStage) return;
    pointerOverStage = true;
    renderOverlays();
  });
  stage.addEventListener("pointerleave", (event) => {
    if (event.pointerType === "touch") return;
    pointerOverStage = false;
    renderOverlays();
  });
  stage.addEventListener("pointerdown", (event) => {
    if (event.pointerType !== "touch" || event.target !== video || !informationExpired) return;
    touchVisible = !touchVisible;
    renderOverlays();
  });
  stage.addEventListener("focusin", renderOverlays);
  stage.addEventListener("focusout", () => queueMicrotask(renderOverlays));
  show(false);
}

// Mount
document.getElementById("stack-expressionism")?.append(...expressionism.map(panel));
document.getElementById("downloads")?.append(...downloads.map(dl));
document.addEventListener("play", (event) => {
  if (!(event.target instanceof HTMLMediaElement)) return;
  gallerySound.attach(event.target);   // the videos in the Behavioral Expressionism section, too
  document.querySelectorAll("video, audio").forEach((media) => {
    if (media !== event.target) media.pause();
  });
}, true);
initExhibition();
