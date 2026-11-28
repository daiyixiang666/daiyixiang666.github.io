export type Lang = 'en' | 'zh';
export const langs: Lang[] = ['en', 'zh'];

// Site copy. Edit the Chinese strings here; the English ones are translations of them.
export const ui = {
  en: {
    htmlLang: 'en',
    site: 'learning',
    intro: 'Independent researcher working on reinforcement learning for generative models, especially diffusion and flow models.',
    homeDescription: 'Notes on reinforcement learning for generative models, diffusion models, and optimization.',
    toc: 'ON THIS PAGE',
    skip: 'Skip to article',
  },
  zh: {
    htmlLang: 'zh-CN',
    site: 'learning',
    intro: '独立研究者，关注生成模型的强化学习，尤其是扩散模型与流模型。',
    homeDescription: '关于生成模型强化学习、扩散模型与优化的笔记。',
    toc: '本页目录',
    skip: '跳到正文',
  },
} as const;

export const langLabel: Record<Lang, string> = { en: 'EN', zh: '中文' };

// Homepage order. `file` is the markdown name in src/content/ (English) and src/content/zh/ (Chinese).
export const posts = [
  { slug: 'when-the-reward-model-lies', file: 'reward-noise' },
  { slug: 'understanding-optimizers-through-norms', file: 'norms' },
];

export const prefix = (lang: Lang) => (lang === 'zh' ? '/zh' : '');
export const homeHref = (lang: Lang) => `${prefix(lang)}/`;
export const postHref = (lang: Lang, slug: string) => `${prefix(lang)}/posts/${slug}/`;

type MdModule = {
  Content: any;
  frontmatter: { title: string; description: string };
  getHeadings: () => { depth: number; slug: string; text: string }[];
};

const enFiles = import.meta.glob<MdModule>('./content/*.md', { eager: true });
const zhFiles = import.meta.glob<MdModule>('./content/zh/*.md', { eager: true });

export function postModule(lang: Lang, file: string): MdModule | undefined {
  return lang === 'zh' ? zhFiles[`./content/zh/${file}.md`] : enFiles[`./content/${file}.md`];
}

export function postsIn(lang: Lang) {
  return posts.flatMap((p) => {
    const mod = postModule(lang, p.file);
    return mod ? [{ ...p, mod }] : [];
  });
}
