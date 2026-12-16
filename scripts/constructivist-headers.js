'use strict';

// Constructivist header images for the timeline, categories and tags pages,
// drawn from the site's own data at build time:
//
//   img/headers/archives.svg    one disc per year, sized by its post count
//   img/headers/categories.svg  one bar per category, height = post count,
//                               split into its sub-categories
//   img/headers/tags.svg        one disc per tag, sized by its post count
//
// All three share one composition (ground, a band rising at -12°, a large
// disc, thin rules); each page takes its colours from a Touhou character in
// PALETTES below. The page title is set as a tilted block by custom.css, which
// must use the same colours (selector: #page-header[style*='headers/<page>']).

const { escapeHTML } = require('hexo-util');

// paper: ground · band: the rising band · onBand: text and strokes on the band
// ink: dark shapes and labels · onInk: text on ink · alt: second data colour
// accent: highlights and the thin rule
const PALETTES = {
  // 古明地恋: blouse cream, hair green, hat black, closed third eye violet
  archives: {
    paper: '#f3ead0',
    band: '#43906c',
    onBand: '#f6f0da',
    ink: '#26232b',
    onInk: '#f3ead0',
    alt: '#43906c',
    accent: '#7468c8',
  },
  // 古明地觉: pale lilac, open third eye crimson, deep plum, dress light blue
  categories: {
    paper: '#f2e7ee',
    band: '#c4456c',
    onBand: '#fbeff4',
    ink: '#2d2438',
    onInk: '#f2e7ee',
    alt: '#c4456c',
    accent: '#86b6dc',
  },
  // 雾雨魔理沙: apron white, hair gold, witch black, magic purple
  tags: {
    paper: '#f4f1e6',
    band: '#e3b23c',
    onBand: '#1f1c1a',
    ink: '#1f1c1a',
    onInk: '#f4f1e6',
    alt: '#7a52b3',
    accent: '#7a52b3',
  },
};

const W = 1920;
const H = 400;
const ANGLE = -12;
const FONT = "'Helvetica Neue', Arial, 'PingFang SC', 'Noto Sans CJK SC', sans-serif";

const n = (v) => Math.round(v * 10) / 10;

// Ground, band, rules and disc shared by every header. `data` is drawn in a
// frame rotated by ANGLE whose x axis is the top edge of the band.
// Keep dark shapes out of the top ~100 units on the right: the nav sits there,
// and wide screens crop the top of the image.
function frame(p, { data, disc }) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">
<defs><filter id="grain" x="0" y="0" width="100%" height="100%">
<feTurbulence type="fractalNoise" baseFrequency=".8" numOctaves="2" stitchTiles="stitch"/>
<feColorMatrix values="0 0 0 0 .1 0 0 0 0 .09 0 0 0 0 .08 0 0 0 .55 0"/>
</filter></defs>
<rect width="${W}" height="${H}" fill="${p.paper}"/>
${disc}
<g transform="translate(930 290) rotate(${ANGLE})" font-family="${FONT}">
<rect x="-1300" y="0" width="2600" height="56" fill="${p.band}"/>
<rect x="-1300" y="70" width="2600" height="3" fill="${p.ink}"/>
<rect x="-1300" y="-178" width="2600" height="2" fill="${p.accent}" opacity=".8"/>
${data}
</g>
<rect width="${W}" height="${H}" filter="url(#grain)" opacity=".35"/>
</svg>
`;
}

// Five-pointed star centred on (cx, cy).
function star(cx, cy, r, fill) {
  const pts = [];
  for (let i = 0; i < 10; i++) {
    const rad = i % 2 ? r * 0.42 : r;
    const a = (Math.PI / 5) * i - Math.PI / 2;
    pts.push(`${n(cx + rad * Math.cos(a))},${n(cy + rad * Math.sin(a))}`);
  }
  return `<polygon points="${pts.join(' ')}" fill="${fill}"/>`;
}

// Years along the band: a tick, a disc above (area ~ posts), the year below.
// Large disc: Koishi's closed third eye.
function archivesSvg(posts) {
  const p = PALETTES.archives;
  const byYear = new Map();
  posts.each((post) => byYear.set(post.date.year(), (byYear.get(post.date.year()) || 0) + 1));
  const years = [...byYear.entries()].sort((a, b) => a[0] - b[0]);
  const x0 = -40;
  const span = 480;
  const step = years.length > 1 ? span / (years.length - 1) : 0;
  const items = years
    .map(([year, count], i) => {
      const x = n(x0 + i * step);
      const r = n(11 + 7 * Math.sqrt(count));
      const fill = i % 2 ? p.alt : p.ink;
      return (
        `<rect x="${x - 2}" y="-18" width="4" height="18" fill="${p.ink}"/>` +
        `<circle cx="${x}" cy="${n(-r - 24)}" r="${r}" fill="${fill}"/>` +
        `<text x="${x}" y="${n(-r - 24 + r * 0.34)}" font-size="${n(r * 0.95)}" font-weight="800" fill="${p.onInk}" text-anchor="middle">${count}</text>` +
        `<text x="${x}" y="40" font-size="28" font-weight="800" fill="${p.onBand}" text-anchor="middle" letter-spacing="2">${year}</text>`
      );
    })
    .join('\n');
  const axis = `<rect x="${x0 - 120}" y="-4" width="${span + 240}" height="4" fill="${p.ink}"/>`;
  const [cx, cy] = [1590, 372];
  return frame(p, {
    data: axis + '\n' + items,
    disc:
      `<circle cx="${cx}" cy="${cy}" r="190" fill="${p.accent}"/>` +
      `<circle cx="${cx}" cy="${cy}" r="110" fill="none" stroke="${p.paper}" stroke-width="3"/>` +
      `<path d="M${cx - 92} ${cy - 6} Q${cx} ${cy + 46} ${cx + 92} ${cy - 6}" fill="none" stroke="${p.ink}" stroke-width="10" stroke-linecap="round"/>`,
  });
}

// Top-level categories as bars standing on the band, segmented by children.
// Large disc: Satori's open third eye.
function categoriesSvg(categories) {
  const p = PALETTES.categories;
  const tops = categories.filter((c) => !c.parent).sort('name').toArray();
  const childrenOf = (cat) => categories.filter((c) => c.parent === cat._id).sort('name').toArray();
  const unit = 22;
  const barW = 74;
  const gap = 18;
  const x0 = -80;
  const items = tops
    .map((cat, i) => {
      const x = x0 + i * (barW + gap);
      const kids = childrenOf(cat).filter((k) => k.length);
      const parts = kids.length ? kids.map((k) => k.length) : [cat.length];
      let top = 0;
      const segs = parts
        .map((count, j) => {
          const h = unit * count;
          const fill = kids.length ? (j % 2 ? p.alt : p.ink) : i % 3 === 1 ? p.accent : p.ink;
          const seg = `<rect x="${x}" y="${-(top + h)}" width="${barW}" height="${h - (j < parts.length - 1 ? 4 : 0)}" fill="${fill}"/>`;
          top += h;
          return seg;
        })
        .join('');
      return (
        segs +
        `<text x="${x}" y="${-top - 10}" font-size="24" font-weight="800" fill="${p.ink}">${cat.length}</text>` +
        `<text x="${x + barW / 2}" y="36" font-size="17" font-weight="700" fill="${p.onBand}" text-anchor="middle" letter-spacing="1">${escapeHTML(cat.name)}</text>`
      );
    })
    .join('\n');
  const [cx, cy] = [1590, 360];
  return frame(p, {
    data: items,
    disc:
      `<circle cx="${cx}" cy="${cy}" r="178" fill="${p.ink}"/>` +
      `<circle cx="${cx}" cy="${cy}" r="92" fill="${p.band}"/>` +
      `<circle cx="${cx}" cy="${cy}" r="36" fill="${p.ink}"/>` +
      `<circle cx="${cx - 34}" cy="${cy - 40}" r="12" fill="${p.paper}"/>` +
      `<rect x="1190" y="366" width="130" height="16" fill="${p.accent}"/>`,
  });
}

// Tags as discs strung along the band: large ones above, the rest on the band.
// Large disc: a ring with Marisa's star.
function tagsSvg(tags) {
  const p = PALETTES.tags;
  const list = tags
    .filter((t) => t.length)
    .sort('name')
    .toArray();
  const x0 = -90;
  const span = 560;
  const step = list.length > 1 ? span / (list.length - 1) : 0;
  const items = list
    .map((tag, i) => {
      const x = n(x0 + i * step);
      const r = n(6 + 6.5 * Math.sqrt(tag.length));
      if (i % 2 === 0) {
        const fill = tag.length >= 3 ? p.alt : p.ink;
        return `<circle cx="${x}" cy="${n(-r - 10 - (i % 4 ? 0 : 34))}" r="${r}" fill="${fill}"><title>${escapeHTML(tag.name)}</title></circle>`;
      }
      return `<circle cx="${x}" cy="28" r="${Math.min(r, 22)}" fill="none" stroke="${p.onBand}" stroke-width="3"><title>${escapeHTML(tag.name)}</title></circle>`;
    })
    .join('\n');
  const [cx, cy] = [1610, 250];
  return frame(p, {
    data: items,
    disc:
      `<circle cx="${cx}" cy="${cy}" r="136" fill="none" stroke="${p.ink}" stroke-width="22"/>` +
      `<circle cx="${cx}" cy="${cy}" r="62" fill="${p.accent}"/>` +
      star(cx, cy, 46, p.band),
  });
}

hexo.extend.generator.register('constructivist-headers', function (locals) {
  return [
    { path: 'img/headers/archives.svg', data: archivesSvg(locals.posts) },
    { path: 'img/headers/categories.svg', data: categoriesSvg(locals.categories) },
    { path: 'img/headers/tags.svg', data: tagsSvg(locals.tags) },
  ];
});
