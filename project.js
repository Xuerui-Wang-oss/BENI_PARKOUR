// Clips play only while they are on screen. The clips inside a [data-sync] element start together; a clip that ends
// holds its last frame until all of them have ended, then all start again. Every other clip loops on its own.
const RESTART_DELAY = 1500; // ms
const motionButton = document.getElementById('motion');
const groups = new Map(); // Observed element -> its clips.
for (const video of document.querySelectorAll('video')) {
  const element = video.closest('[data-sync]') ?? video;
  groups.set(element, [...(groups.get(element) ?? []), video]);
}
const visible = new Set();
let paused = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function update(element) {
  for (const video of groups.get(element)) {
    if (paused || !visible.has(element)) video.pause();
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
