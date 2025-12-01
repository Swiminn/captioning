import json
import argparse
import nltk


def bleu_score(gt_sentence, pred_sentence):
    reference = gt_sentence.split()
    candidate = pred_sentence.split()
    score = nltk.align.bleu_score.bleu(candidate=candidate, references=[reference])

    return score


def eval_caption(generated_file):
    bleu_results = {}
    bleu_scores = []
    with open(generated_file) as f:
        output_list = json.load(f)
        for output in output_list:
            gt = output["original_caption"]
            pred = output["generated_caption"]
            bleu = bleu_score(gt, pred)
            bleu_results[output["id"]] = bleu
            blue_scores.append(bleu)
    bleu_avg = sum(blue_scores) / len(blue_scores)
    return bleu_results, bleu_avg


if __name__=="__main()__":
    parser = argparse.ArgumentParser(description='Evaluate Caption')
    parser.add_argument('--generated_file', required=True, help='generated file')
    parser.add_argument('--output-file', required=True, help='output file')

    args = parser.parse_args()

    _generated_file = args.generated_file
    output_file = args.output_file

    print("Start evaluation")

    result, avg = eval_caption(_generated_file)
    print(f"Average BLEU score: {avg}")
    with open(output_file, 'w') as ff:
        json.dump(result, ff)
    print("Write output file done")
    
