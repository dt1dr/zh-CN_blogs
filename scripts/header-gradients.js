'use strict';

// Gradient page headers built from series colours.
//
// - Category / tag pages: the colours of the series whose posts the page lists,
//   most posts first (written into theme.category_per_img / tag_per_img, which
//   Butterfly already reads; explicit entries in _config.butterfly.yml win).
// - Any page or post with `header_colors: [...]` in its front-matter gets a
//   gradient of those colours (used by the about page).
//
// Colours come from `series_colors` in _config.butterfly.yml, keyed by series
// name, or by innermost category name for posts without a series.
// Stops are interpolated in OKLCH and emitted as plain hex so that, e.g.,
// navy → amber does not pass through grey and needs no modern CSS support.

const ANGLE = 120;
// Soft light from the top-left corner. No "/" allowed in the value: Butterfly
// treats anything containing one as an image path.
const SHEEN = 'radial-gradient(ellipse at 12% 0%, rgba(255,255,255,.24), rgba(255,255,255,0) 58%)';

// ---------- OKLab / OKLCH ----------

const toLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toGamma = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);

function hexToOklch(hex) {
  const n = parseInt(hex.replace('#', ''), 16);
  const [r, g, b] = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => toLinear(v / 255));
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  const L = 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s;
  const A = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
  const B = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
  return [L, Math.hypot(A, B), ((Math.atan2(B, A) * 180) / Math.PI + 360) % 360];
}

function oklchToRgb(L, C, h) {
  const a = C * Math.cos((h * Math.PI) / 180);
  const b = C * Math.sin((h * Math.PI) / 180);
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ];
}

function oklchToHex([L, C, h]) {
  // Lower chroma until the colour fits in sRGB.
  let rgb = oklchToRgb(L, C, h);
  for (let c = C; c > 0 && rgb.some((v) => v < -1e-4 || v > 1 + 1e-4); c -= 0.004) {
    rgb = oklchToRgb(L, c, h);
  }
  return (
    '#' +
    rgb
      .map((v) => Math.round(toGamma(Math.min(1, Math.max(0, v))) * 255))
      .map((v) => v.toString(16).padStart(2, '0'))
      .join('')
  );
}

function mix([L1, C1, h1], [L2, C2, h2], t) {
  let dh = h2 - h1;
  if (dh > 180) dh -= 360;
  if (dh < -180) dh += 360;
  return [L1 + (L2 - L1) * t, C1 + (C2 - C1) * t, (h1 + dh * t + 360) % 360];
}

// ---------- Gradients ----------

function gradient(hexes) {
  let anchors = hexes.map(hexToOklch);
  if (anchors.length === 1) {
    // One colour: a slightly darker, cooler start and a lighter, warmer end.
    const [L, C, h] = anchors[0];
    anchors = [[L - 0.06, C, h - 14], [L, C, h], [Math.min(0.92, L + 0.08), C * 0.9, h + 22]];
  }
  const stops = [anchors[0]];
  for (let i = 1; i < anchors.length; i++) {
    // Midpoints a little less saturated, so the blend never outshouts its ends.
    const [L, C, h] = mix(anchors[i - 1], anchors[i], 0.5);
    stops.push([L, C * 0.82, h], anchors[i]);
  }
  const body = stops
    .map((c, i) => `${oklchToHex(c)} ${Math.round((i / (stops.length - 1)) * 100)}%`)
    .join(', ');
  return `${SHEEN}, linear-gradient(${ANGLE}deg, ${body})`;
}

// ---------- Which colours a page gets ----------

function deepestCategory(post) {
  const cats = post.categories.toArray();
  const parents = new Set(cats.map((c) => c.parent).filter(Boolean));
  return cats.find((c) => !parents.has(c._id)) || cats[0];
}

function postColor(post, palette) {
  if (post.series && palette[post.series]) return palette[post.series];
  const cat = deepestCategory(post);
  return cat ? palette[cat.name] : undefined;
}

// Colours of a set of posts, most frequent first (ties: most recent first).
function colorsOf(posts, palette, limit = 3) {
  const seen = new Map();
  posts.sort('-date').each((post) => {
    const c = postColor(post, palette);
    if (c) seen.set(c, (seen.get(c) || 0) + 1);
  });
  return [...seen.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([c]) => c);
}

let built = null;
let userCategoryImg = null;
let userTagImg = null;

hexo.on('generateBefore', () => {
  built = null;
});

function build(hexo, theme) {
  const palette = theme.series_colors || {};
  if (userCategoryImg === null) userCategoryImg = { ...(theme.category_per_img || {}) };
  if (userTagImg === null) userTagImg = { ...(theme.tag_per_img || {}) };

  const categories = {};
  hexo.locals.get('categories').each((cat) => {
    const colors = colorsOf(cat.posts, palette);
    if (colors.length) categories[cat.name] = gradient(colors);
  });
  const tags = {};
  hexo.locals.get('tags').each((tag) => {
    const colors = colorsOf(tag.posts, palette);
    if (colors.length) tags[tag.name] = gradient(colors);
  });
  theme.category_per_img = { ...categories, ...userCategoryImg };
  theme.tag_per_img = { ...tags, ...userTagImg };
  return true;
}

hexo.extend.filter.register('template_locals', function (locals) {
  if (!built) built = build(this, locals.theme);
  const page = locals.page;
  // Respect a top_img set in front-matter; recompute the ones set here.
  if (!page || (page.top_img && !page.__autoTopImg)) return locals;

  if (Array.isArray(page.header_colors) && page.header_colors.length) {
    page.top_img = gradient(page.header_colors.map(String));
    page.__autoTopImg = true;
  }
  return locals;
});
