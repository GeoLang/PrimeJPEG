// Draws the icons the page uses from @unlocalhosted/dither-icons into public/icons, as small
// PNGs the stylesheet uses as masks: the button icons, and what the card icons show until the
// library's animated components load.
//
//   node icons.mjs
import { mkdirSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import sharp from 'sharp';
import * as icons from '@unlocalhosted/dither-icons';

// 48px on the cards, 24px inside buttons and links; drawn at twice that for sharp screens.
const large = ['Layers', 'ExpandView', 'SavePreferences', 'Cpu', 'Lock', 'Unlock', 'Bolt', 'Tensor', 'Folder', 'Sliders', 'Network', 'Play', 'File', 'Lifebuoy', 'Mail', 'Bug', 'Upload'];
const small = ['ArrowRight', 'Gauge', 'Copy', 'Check', 'ExternalLink', 'Download'];

mkdirSync('public/icons', { recursive: true });
const draw = (name, px, as = '') => {
  const svg = renderToStaticMarkup(createElement(icons[`${name}Icon`], { size: px, texture: 'dither' }));
  const file = name.replace(/(?!^)[A-Z]/g, '-$&').toLowerCase() + as;
  return sharp(Buffer.from(svg), { density: 72 * (px / 24) }).resize(px, px).png({ palette: true }).toFile(`public/icons/${file}.png`);
};
await Promise.all([...large.map((n) => draw(n, 96)), ...small.map((n) => draw(n, 48)), draw('Upload', 48, '-s')]);
