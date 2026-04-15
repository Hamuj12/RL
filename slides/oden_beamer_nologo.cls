%% 2020 ODEN INSTITUTE BEAMER TEMPLATE (local no-logo variant)
%
%% Derived from oden_beamer.cls with neutral footer text and no title logo.

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{oden_beamer_nologo}[2026/04/14 Oden Institute Beamer Template without lab branding]

% Preliminary declarations ----------------------------------------------------

\RequirePackage{xcolor}
\definecolor{oden_blue}{RGB}{0, 169, 183}
\definecolor{oden_blue_dark}{RGB}{0, 112, 121}
\definecolor{burnt_orange}{RGB}{192, 81, 27}
\definecolor{accent_orange}{RGB}{236, 138, 63}
\definecolor{charcoal}{RGB}{51, 63, 72}
\definecolor{chalk}{RGB}{220, 220, 220}
\colorlet{themedark}{burnt_orange}
\colorlet{themelight}{accent_orange}

% Set footer dimensions for default 4:3 aspect ratio.
\newcommand{\Ltitlefooterboxwidth}{.45\paperwidth}
\newcommand{\Mtitlefooterboxwidth}{.45\paperwidth}
\newcommand{\Rtitlefooterboxwidth}{.10\paperwidth}

% LIGHT THEME (dark on light; default).
\colorlet{text}{charcoal}
\colorlet{highlight}{themedark}
\colorlet{pagebackground}{white}
\colorlet{boxbackground}{themelight!20}
\colorlet{unhighlight}{white}

% Neutral footer text for this presentation.
\newcommand{\presentationfooterleft}{NBV via RL}
\newcommand{\presentationfootermiddle}{Hamza Mujtaba}

% Class options ---------------------------------------------------------------

\DeclareOption{blue}{
    \colorlet{themelight}{oden_blue}
    \colorlet{themedark}{oden_blue_dark}
    \colorlet{highlight}{themedark}
    \colorlet{boxbackground}{themelight!20}
}
\DeclareOption{dark}{
    \colorlet{text}{chalk}
    \colorlet{highlight}{themelight}
    \colorlet{unhighlight}{chalk}
    \colorlet{pagebackground}{charcoal}
    \colorlet{boxbackground}{chalk}
}

\DeclareOption{aspectratio=169}{
    \renewcommand{\Ltitlefooterboxwidth}{.45\paperwidth}
    \renewcommand{\Mtitlefooterboxwidth}{.45\paperwidth}
    \renewcommand{\Rtitlefooterboxwidth}{.10\paperwidth}
    \PassOptionsToClass{\CurrentOption}{beamer}
}
\DeclareOption{aspectratio=1610}{
    \renewcommand{\Ltitlefooterboxwidth}{.45\paperwidth}
    \renewcommand{\Mtitlefooterboxwidth}{.45\paperwidth}
    \renewcommand{\Rtitlefooterboxwidth}{.10\paperwidth}
    \PassOptionsToClass{\CurrentOption}{beamer}
}

\DeclareOption*{\PassOptionsToClass{\CurrentOption}{beamer}}
\ProcessOptions\relax

% Beamer configuration --------------------------------------------------------

\LoadClass{beamer}
\usetheme{Boadilla}

\usefonttheme{professionalfonts}
\setbeamertemplate{section in toc}
    {\inserttocsectionnumber.~\inserttocsection}
\setbeamertemplate{itemize items}{$\bullet$}
\setbeamertemplate{enumerate items}[default]
\setbeamertemplate{blocks}[default]
\setbeamertemplate{navigation symbols}{}
\setbeamertemplate{section in toc shaded}[default][50]
\setbeamerfont{section in toc}{size=\large}
\setbeamercovered{transparent=0}

\setbeamercolor{title}{fg=highlight}
\setbeamercolor{frametitle}{fg=highlight}
\setbeamercolor{structure}{fg=highlight}
\setbeamercolor{normal text}{bg=pagebackground,fg=text}
\setbeamercolor{block title}{bg=highlight,fg=unhighlight}
\setbeamercolor{block body}{bg=boxbackground,fg=charcoal}
\setbeamercolor{title in head/foot}{bg=themedark,fg=unhighlight}
\setbeamercolor{author in head/foot}{bg=themelight,fg=unhighlight}

\setbeamertemplate{footline}
{
    \leavevmode
    \ifnum \insertpagenumber=1
        \begin{beamercolorbox}[wd=\Ltitlefooterboxwidth,ht=3.5em,dp=1ex,leftskip=1.2em]{title in head/foot}
            \vbox to 3.5em{\vfil\scriptsize\presentationfooterleft\vfil}
        \end{beamercolorbox}%
        \begin{beamercolorbox}[wd=\Mtitlefooterboxwidth,ht=3.5em,dp=1ex,center]{author in head/foot}
            \vbox to 3.5em{\vfil\scriptsize\presentationfootermiddle\vfil}
        \end{beamercolorbox}%
        \begin{beamercolorbox}[wd=\Rtitlefooterboxwidth,ht=3.5em,dp=1ex,center]{block body}
            \vbox to 3.5em{\vfil\scriptsize\insertframenumber/\inserttotalframenumber\vfil}
        \end{beamercolorbox}
    \else
        \begin{beamercolorbox}[wd=.45\paperwidth,ht=2.75ex,dp=1ex,leftskip=1.0em]{title in head/foot}
            \small\presentationfooterleft
        \end{beamercolorbox}%
        \begin{beamercolorbox}[wd=.45\paperwidth,ht=2.5ex,dp=1ex,center]{author in head/foot}
            \small\presentationfootermiddle
        \end{beamercolorbox}%
        \begin{beamercolorbox}[wd=.10\paperwidth,ht=2.75ex,dp=1ex,center]{block body}
            \small\insertframenumber/\inserttotalframenumber
        \end{beamercolorbox}
    \fi
}
