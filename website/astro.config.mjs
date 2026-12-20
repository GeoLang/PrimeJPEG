import { defineConfig } from 'astro/config';
import sitemap from '@astrojs/sitemap';
import starlight from '@astrojs/starlight';

// The address the site is served from: canonical links, the sitemap and social cards use it.
// The demo's codec may start threads only on a cross-origin isolated page; public/_headers says
// the same to the host that serves the built site.
const isolated = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };

export default defineConfig({
  site: 'https://primejpeg.bentopdf.com',
  vite: { server: { headers: isolated }, preview: { headers: isolated } },
  integrations: [
    sitemap(),
    // The documentation, under /docs: its pages are the Markdown files of src/content/docs/docs.
    starlight({
      title: 'PrimeJPEG',
      logo: { src: './public/favicon.svg' },
      favicon: '/favicon.svg',
      disable404Route: true,
      social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/alam00000/PrimeJPEG' }],
      customCss: ['@fontsource-variable/instrument-sans', '@fontsource/departure-mono', './src/styles/docs.css'],
      // The site follows the system's light or dark setting and has no switch; nor do the docs.
      components: { ThemeSelect: './src/components/NoThemeSelect.astro' },
      expressiveCode: { styleOverrides: { borderRadius: '0' } },
      sidebar: [
        {
          label: 'Get started',
          items: [
            { label: 'Overview', link: '/docs/' },
            { label: 'Quickstart', link: '/docs/quickstart/' },
            { label: 'Install', link: '/docs/install/' },
          ],
        },
        {
          label: 'Guides',
          items: [
            { label: 'Decode a picture', link: '/docs/decode/' },
            { label: 'Decode part of a picture', link: '/docs/partial/' },
            { label: 'Encode a picture', link: '/docs/encode/' },
            { label: 'Untrusted files', link: '/docs/untrusted/' },
            { label: 'Replace OpenJPEG', link: '/docs/openjpeg/' },
          ],
        },
        {
          label: 'Command line',
          items: [
            { label: 'Overview', link: '/docs/cli/' },
            { label: 'Decoding', link: '/docs/cli/decode/' },
            { label: 'Encoding', link: '/docs/cli/encode/' },
          ],
        },
        {
          label: 'Libraries',
          items: [
            { label: 'Python', link: '/docs/libraries/python/' },
            { label: 'Node.js', link: '/docs/libraries/node/' },
            { label: 'Browser', link: '/docs/libraries/wasm/' },
            { label: 'Rust', link: '/docs/libraries/rust/' },
            { label: 'C and C++', link: '/docs/libraries/c/' },
            { label: 'Java, .NET, Go and Swift', link: '/docs/libraries/others/' },
          ],
        },
        {
          label: 'Reference',
          items: [
            { label: 'Formats and features', link: '/docs/formats/' },
            { label: 'Benchmarks', link: '/#benchmarks' },
            { label: 'PrimeJPEG Plus', link: '/plus' },
          ],
        },
      ],
    }),
  ],
  devToolbar: { enabled: false },
});
