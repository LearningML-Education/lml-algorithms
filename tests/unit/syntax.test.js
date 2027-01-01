import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

const src = path.resolve(__dirname, '../../src');
const files = readdirSync(src, { recursive: true }).filter((file) => file.endsWith('.js'));

// The package is published without compiling, and lml-scratch-gui bundles it with
// webpack 4, whose parser does not know these operators.
describe('source syntax', () => {
  it.each(files)('has no optional chaining or nullish coalescing (%s)', (file) => {
    expect(readFileSync(path.join(src, file), 'utf8')).not.toMatch(/\?\?|\?\.(?!\d)/);
  });
});
