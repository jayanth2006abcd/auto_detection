/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        neon: {
          cyan: '#00f3ff',
          blue: '#1e40af',
          purple: '#d946ef',
          pink: '#f472b6',
        },
        dark: {
          bg: '#0a0a0c',
          card: '#16161a',
        }
      },
      backgroundImage: {
        'glass-gradient': 'linear-gradient(135deg, rgba(255, 255, 255, 0.1), rgba(255, 255, 255, 0.05))',
      },
      boxShadow: {
        'neon-cyan': '0 0 15px rgba(0, 243, 255, 0.5)',
        'neon-purple': '0 0 15px rgba(217, 70, 239, 0.5)',
      }
    },
  },
  plugins: [],
}
