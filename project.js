// Clips play only while they are on screen. The clips inside a [data-sync] element start together, once all are loaded;
// a clip that ends holds its last frame until all of them have ended, then all start again. Every other clip loops on
// its own.
const RESTART_DELAY = 1500; // ms
const LOAD_LIMIT = 10000; // ms
const motionButton = document.getElementById('motion');
const groups = new Map(); // Observed element -> its clips.
for (const video of document.querySelectorAll('video')) {
  const element = video.closest('[data-sync]') ?? video;
  groups.set(element, [...(groups.get(element) ?? []), video]);
}
const visible = new Set();
const loads = new Map(); // [data-sync] element -> promise that its clips are loaded.
let paused = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// Resolves when every clip has loaded enough to play through. Some phones load nothing before play, hence the limit.
function loaded(videos) {
  const each = videos.map(video => new Promise(resolve => {
    if (video.readyState === 4) resolve();
    video.addEventListener('canplaythrough', resolve, { once: true });
    video.preload = 'auto';
  }));
  return Promise.race([Promise.all(each), new Promise(resolve => setTimeout(resolve, LOAD_LIMIT))]);
}

async function update(element) {
  const videos = groups.get(element);
  const playing = () => !paused && visible.has(element);
  if (playing() && videos.length > 1) {
    if (!loads.has(element)) loads.set(element, loaded(videos));
    await loads.get(element);
  }
  for (const video of videos) {
    if (!playing()) video.pause();
    else if (!video.ended) video.play().catch(() => {});
  }
}

const observer = new IntersectionObserver(entries => {
  for (const { target, isIntersecting } of entries) {
    if (isIntersecting) visible.add(target);
    else visible.delete(target);
    update(target);
  }
}, { threshold: 0.2 });

for (const [element, videos] of groups) {
  observer.observe(element);
  for (const video of videos) {
    video.addEventListener('ended', () => {
      if (!videos.every(other => other.ended)) return;
      setTimeout(() => {
        for (const other of videos) other.currentTime = 0;
        update(element);
      }, RESTART_DELAY);
    });
  }
}

function label() {
  motionButton.textContent = paused ? 'Play videos' : 'Pause videos';
}
label();
motionButton.hidden = false;
motionButton.addEventListener('click', () => {
  paused = !paused;
  label();
  for (const element of groups.keys()) update(element);
});

const copyButton = document.getElementById('copy');
const bibtex = document.getElementById('bibtex');
copyButton.hidden = false;
copyButton.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(bibtex.textContent);
    copyButton.textContent = 'Copied';
  } catch {
    window.getSelection().selectAllChildren(bibtex);
    copyButton.textContent = 'Selected · Ctrl/Cmd + C';
  }
  setTimeout(() => { copyButton.textContent = 'Copy BibTeX'; }, 2400);
});
