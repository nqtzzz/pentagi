import { cn } from '@/lib/utils';

interface ClaudeCodeProps extends React.SVGProps<SVGSVGElement> {
    className?: string;
}

const ClaudeCode = ({ className, ...props }: ClaudeCodeProps) => {
    return (
        <svg
            className={cn(className)}
            fill="none"
            stroke="currentColor"
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth="2"
            viewBox="0 0 24 24"
            {...props}
        >
            <title>Claude Code</title>
            <path d="M3 5h18M3 12h18M3 19h18" opacity="0.15" />
            <path
                d="M13.827 3.52h3.603L24 20h-3.603l-6.57-16.48zm-7.258 0h3.767L16.906 20h-3.674l-1.343-3.461H5.017l-1.344 3.46H0L6.57 3.522zm4.132 9.959L8.453 7.687 6.205 13.48H10.7z"
                fill="currentColor"
                stroke="none"
            />
            <rect x="14" y="14" width="9" height="8" rx="1.5" fill="currentColor" stroke="none" opacity="0.92" />
            <path d="M16 18l1.5 1.5L21 16" stroke="white" strokeWidth="1.6" />
        </svg>
    );
};

export default ClaudeCode;
