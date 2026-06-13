import java.io.IOException;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

/**
 * StudentGrades is a MapReduce program that calculates the average marks 
 * of students across subjects and determines their final letter grades.
 * Input format: CSV format: "StudentName,Subject,Marks"
 * Example input:
 * Alice,Math,85
 * Alice,English,92
 * Bob,Math,45
 */
public class StudentGrades {

    // Mapper class: maps each line to key-value pairs (StudentName, Marks)
    public static class GradeMapper extends Mapper<Object, Text, Text, IntWritable> {
        private Text studentName = new Text();
        private IntWritable marks = new IntWritable();

        @Override
        public void map(Object key, Text value, Context context) throws IOException, InterruptedException {
            String line = value.toString().trim();
            if (line.isEmpty()) {
                return;
            }

            // Split by comma
            String[] tokens = line.split(",");
            if (tokens.length >= 3) {
                try {
                    String name = tokens[0].trim();
                    int score = Integer.parseInt(tokens[2].trim());
                    
                    studentName.set(name);
                    marks.set(score);
                    context.write(studentName, marks);
                } catch (NumberFormatException e) {
                    // Ignore lines with malformed marks
                    System.err.println("Skipping invalid line: " + line);
                }
            }
        }
    }

    // Reducer class: computes average marks and maps to a letter grade
    public static class GradeReducer extends Reducer<Text, IntWritable, Text, Text> {
        private Text result = new Text();

        @Override
        public void reduce(Text key, Iterable<IntWritable> values, Context context) throws IOException, InterruptedException {
            int sum = 0;
            int count = 0;
            
            for (IntWritable val : values) {
                sum += val.get();
                count++;
            }
            
            if (count == 0) {
                return;
            }

            double average = (double) sum / count;
            String grade;
            
            // Assign letter grade based on average marks
            if (average >= 90) {
                grade = "A+ (Excellent)";
            } else if (average >= 80) {
                grade = "A (Very Good)";
            } else if (average >= 70) {
                grade = "B (Good)";
            } else if (average >= 60) {
                grade = "C (Satisfactory)";
            } else if (average >= 50) {
                grade = "D (Pass)";
            } else {
                grade = "F (Fail)";
            }

            // Format the output string: e.g., "Average: 88.5, Grade: A"
            String outputValue = String.format("Average Marks: %.2f, Grade: %s", average, grade);
            result.set(outputValue);
            context.write(key, result);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            System.err.println("Usage: StudentGrades <input path> <output path>");
            System.exit(-1);
        }

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "student grades calculator");
        
        job.setJarByClass(StudentGrades.class);
        job.setMapperClass(GradeMapper.class);
        // Note: We do not use a combiner here because the average operation is not associative/commutative
        // in a simple way (a combiner would need to track count and sum separately).
        job.setReducerClass(GradeReducer.class);
        
        // Map output key/value types
        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(IntWritable.class);
        
        // Final output key/value types
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);
        
        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));
        
        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }
}
