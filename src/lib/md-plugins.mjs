import remarkMath from 'remark-math';
import remarkDirective from 'remark-directive';
import rehypeKatex from 'rehype-katex';
import { visit } from 'unist-util-visit';
import site from '../site.mjs';

const BOX = { idea: 'The idea in plain words', intuition: 'Picture it', key: 'Key idea', formula: 'Formula box', derive: 'Derivation', example: 'Worked example', trap: 'Trap', note: 'Note', beyond: 'Not from the slides', past: 'Past papers, solved', twist: 'Twists they could ask', facts: 'Tested statements', practice: 'Practice', used: 'In use', wrong: 'Corrected from the slides', summary: 'Summary' };
const text = (n) => n.value ?? (n.children ?? []).map(text).join('');

/** :::box[Title], ::viz{name=x}, :::answer[Label]. Inline `:word` is not a directive here, so it is put back as text. */
function siteDirectives() {
  return (tree, file) => {
    const src = String(file.value);
    visit(tree, (node, index, parent) => {
      if (node.type === 'textDirective' && parent) {
        parent.children[index] = { type: 'text', value: src.slice(node.position.start.offset, node.position.end.offset) };
        return;
      }
      if (node.type === 'leafDirective') {
        if (node.name !== 'viz') throw new Error('Unknown leaf directive ' + node.name);
        node.data = { hName: 'div', hProperties: { className: ['viz'], 'data-viz': node.attributes.name }, hChildren: [{ type: 'element', tagName: 'p', properties: { className: ['viz-wait'] }, children: [{ type: 'text', value: 'Loading the animation. It needs JavaScript.' }] }] };
      }
      if (node.type === 'containerDirective') {
        const hasLabel = node.children[0]?.data?.directiveLabel;
        const label = hasLabel ? node.children.shift().children : [{ type: 'text', value: node.name === 'answer' ? 'Show answer' : BOX[node.name] }];
        if (node.name === 'answer' || node.name === 'fold') {
          node.data = { hName: 'details', hProperties: { className: ['answer'] } };
          node.children.unshift({ type: 'paragraph', data: { hName: 'summary' }, children: label });
          return;
        }
        if (!BOX[node.name]) throw new Error('Unknown box ' + node.name + ' in ' + file.path);
        node.data = { hName: 'section', hProperties: { className: ['box', 'box-' + node.name] } };
        const title = [{ type: 'strong', children: [{ type: 'text', value: hasLabel && text({ children: label }) !== BOX[node.name] ? BOX[node.name] + ': ' : '' }, ...label] }];
        node.children.unshift({ type: 'paragraph', data: { hProperties: { className: ['box-title'] } }, children: title });
      }
    });
  };
}
/** Tables and display maths scroll inside themselves, never the page. */
function wrapWide() {
  return (tree) => visit(tree, 'element', (n, i, p) => {
    if (n.tagName === 'table' && p && !p.properties?.className?.includes('scroll')) {
      p.children[i] = { type: 'element', tagName: 'div', properties: { className: ['scroll'], tabIndex: 0 }, children: [n] };
      return i + 1;
    }
  });
}
const BASE = site.base;
function baseLinks() {
  return (tree) => visit(tree, 'element', (n) => {
    if (n.tagName !== 'a') return;
    const h = String(n.properties.href ?? '');
    if (h.startsWith('/')) n.properties.href = BASE + h;
    else if (/^https?:/.test(h)) n.properties.rel = 'noopener';
  });
}
/** Long inline lists such as [0.14, 0.03, ...] may break after a comma, so they fit on a phone. */
function breakLists() {
  return (tree) => visit(tree, 'inlineMath', (n) => {
    let depth = 0, out = '';
    [...n.value].forEach((c, i) => { if (c === '{') depth++; if (c === '}') depth--; out += c === ',' && !depth && n.value[i - 1] !== '\\' && !/\\left/.test(n.value) ? ',\\allowbreak ' : c; });
    n.value = out;
    if (n.data?.hChildren) n.data.hChildren = [{ type: 'text', value: out }];
  });
}
/** @type {any[]} */
export const remarkPlugins = [remarkMath, breakLists, remarkDirective, siteDirectives];
/** @type {any[]} */
export const rehypePlugins = [[rehypeKatex, { throwOnError: true, strict: false }], wrapWide, baseLinks];
